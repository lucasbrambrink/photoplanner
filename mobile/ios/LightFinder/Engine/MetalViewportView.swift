import QuartzCore
import SwiftUI
import UIKit

/// Native `CAMetalLayer`-backed UIView hosting `pp-mobile-core`'s `wgpu` 3D engine directly on Apple Metal,
/// with direct multi-touch tracking (1-finger ground-locked pan, simultaneous 2-finger pinch-zoom +
/// zero-deadzone rotation + vertical pitch tilt, tap/double-tap) plus indirect trackpad gestures.
final class LightFinderMetalHostView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }

    var metalLayer: CAMetalLayer {
        guard let layer = self.layer as? CAMetalLayer else {
            fatalError("Expected CAMetalLayer backing LightFinderMetalHostView")
        }
        return layer
    }

    var onAttachOrResize: ((CAMetalLayer, UInt32, UInt32) -> Void)?
    weak var viewModel: LightFinderViewModel?

    private var lastPixelSize: (UInt32, UInt32) = (0, 0)

    // Direct multi-touch state (zero UIKit recognizer conflict between pinch, rotate, and tilt!)
    private var orderedTouches: [UITouch] = []
    private var singleTouchStartPoint: CGPoint = .zero
    private var singleTouchLastPoint: CGPoint = .zero
    private var singleTouchStartTime: CFTimeInterval = 0
    private var singleTouchMoved: Bool = false
    private var singleTouchIsOrbitModifier: Bool = false
    private var isOneFingerPanning: Bool = false

    private var lastTapTime: CFTimeInterval = 0
    private var lastTapPoint: CGPoint = .zero
    private var pendingSingleTapWork: DispatchWorkItem?

    private var twoFingerLastMid: CGPoint = .zero
    private var twoFingerLastDist: CGFloat = 0
    private var twoFingerLastAngleRad: CGFloat = 0
    private var isTwoFingerActive: Bool = false

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        isMultipleTouchEnabled = true
        isUserInteractionEnabled = true
        configureMetalLayer()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        isMultipleTouchEnabled = true
        isUserInteractionEnabled = true
        configureMetalLayer()
    }

    private func configureMetalLayer() {
        metalLayer.contentsScale = UIScreen.main.scale
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        // Wait for non-zero SwiftUI layout bounds before attaching wgpu's Metal swapchain
        guard bounds.width > 1, bounds.height > 1 else { return }
        let scale = window?.screen.scale ?? UIScreen.main.scale
        metalLayer.contentsScale = scale
        let pw = max(64, UInt32((bounds.width * scale).rounded()))
        let ph = max(64, UInt32((bounds.height * scale).rounded()))
        guard pw != lastPixelSize.0 || ph != lastPixelSize.1 else { return }
        lastPixelSize = (pw, ph)
        onAttachOrResize?(metalLayer, pw, ph)
    }

    func normalizedUV(_ pt: CGPoint) -> (Float, Float) {
        let w = max(1.0, bounds.width)
        let h = max(1.0, bounds.height)
        let u = Float(min(max(pt.x / w, 0.0), 1.0))
        let v = Float(min(max(pt.y / h, 0.0), 1.0))
        return (u, v)
    }

    // MARK: - Direct Multi-Touch Handling (iPhone Touch + iOS Simulator Option-Drag)

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        for t in touches where !orderedTouches.contains(t) {
            orderedTouches.append(t)
        }
        reconfigureTouchMode(event: event)
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let vm = viewModel else { return }

        if orderedTouches.count >= 2 {
            let p0 = orderedTouches[0].location(in: self)
            let p1 = orderedTouches[1].location(in: self)
            let mid = CGPoint(x: (p0.x + p1.x) * 0.5, y: (p0.y + p1.y) * 0.5)
            let dist = max(8.0, hypot(p1.x - p0.x, p1.y - p0.y))
            let angle = atan2(p1.y - p0.y, p1.x - p0.x)

            if !isTwoFingerActive {
                isTwoFingerActive = true
                twoFingerLastMid = mid
                twoFingerLastDist = dist
                twoFingerLastAngleRad = angle
                return
            }

            let (u, v) = normalizedUV(mid)

            // 1. Pinch zoom directly anchored to the 2-finger midpoint
            let scaleDelta = Float(dist / max(8.0, twoFingerLastDist))
            if abs(scaleDelta - 1.0) > 0.0015 {
                vm.bridge.pinchZoomAt(scaleDelta: scaleDelta, uvX: u, uvY: v)
            }

            // 2. Zero-deadzone 2-finger twist rotation (wrapped cleanly across +/-pi)
            var dAngle = angle - twoFingerLastAngleRad
            if dAngle > .pi { dAngle -= 2.0 * .pi }
            if dAngle < -.pi { dAngle += 2.0 * .pi }
            let rotDeg = Float(dAngle * 180.0 / .pi)

            // 3. 2-finger vertical slide tilts 3D pitch (only when fingers translate together)
            let dmy = Float(mid.y - twoFingerLastMid.y)
            let verticalTilt = abs(dmy) > 0.35 ? dmy : 0.0

            if abs(rotDeg) > 0.02 || abs(verticalTilt) > 0.01 {
                vm.bridge.twoFingerOrbit(dxPx: 0, dyPx: verticalTilt, rotationDeltaDeg: rotDeg)
            }

            twoFingerLastMid = mid
            twoFingerLastDist = dist
            twoFingerLastAngleRad = angle
            vm.refreshSnapshot()
            return
        }

        if orderedTouches.count == 1 {
            let loc = orderedTouches[0].location(in: self)
            let dx = Float(loc.x - singleTouchLastPoint.x)
            let dy = Float(loc.y - singleTouchLastPoint.y)
            let totalDist = hypot(loc.x - singleTouchStartPoint.x, loc.y - singleTouchStartPoint.y)
            if totalDist > 6.0 {
                singleTouchMoved = true
                pendingSingleTapWork?.cancel()
            }
            singleTouchLastPoint = loc

            let mods = event?.modifierFlags ?? []
            let orbitModifier = singleTouchIsOrbitModifier
                || mods.contains(.shift)
                || mods.contains(.command)
                || (event?.buttonMask.contains(.secondary) ?? false)

            if orbitModifier {
                if isOneFingerPanning {
                    isOneFingerPanning = false
                    vm.bridge.panEnd()
                }
                vm.bridge.twoFingerOrbit(dxPx: dx, dyPx: dy, rotationDeltaDeg: 0)
                vm.refreshSnapshot()
            } else {
                let (u, v) = normalizedUV(loc)
                if !isOneFingerPanning {
                    isOneFingerPanning = true
                    if vm.liveCompassEnabled {
                        vm.liveCompassEnabled = false
                    }
                    vm.bridge.panBegin(uvX: u, uvY: v)
                }
                vm.bridge.panMove(uvX: u, uvY: v, dxPx: dx, dyPx: dy)
                vm.refreshSnapshot()
            }
        }
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        let wasSingleTouch = (orderedTouches.count == 1 && !isTwoFingerActive)
        let endedPoint = touches.first?.location(in: self) ?? singleTouchLastPoint
        let wasMoved = singleTouchMoved
        let duration = CACurrentMediaTime() - singleTouchStartTime

        for t in touches {
            orderedTouches.removeAll { $0 == t }
        }

        if wasSingleTouch && !wasMoved && duration < 0.32 {
            handleDirectTap(at: endedPoint)
        }

        reconfigureTouchMode(event: event)
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        for t in touches {
            orderedTouches.removeAll { $0 == t }
        }
        reconfigureTouchMode(event: event)
    }

    private func reconfigureTouchMode(event: UIEvent?) {
        guard let vm = viewModel else { return }

        if orderedTouches.count >= 2 {
            pendingSingleTapWork?.cancel()
            if isOneFingerPanning {
                isOneFingerPanning = false
                vm.bridge.panEnd()
            }
            let p0 = orderedTouches[0].location(in: self)
            let p1 = orderedTouches[1].location(in: self)
            twoFingerLastMid = CGPoint(x: (p0.x + p1.x) * 0.5, y: (p0.y + p1.y) * 0.5)
            twoFingerLastDist = max(8.0, hypot(p1.x - p0.x, p1.y - p0.y))
            twoFingerLastAngleRad = atan2(p1.y - p0.y, p1.x - p0.x)
            isTwoFingerActive = true
        } else if orderedTouches.count == 1 {
            isTwoFingerActive = false
            let loc = orderedTouches[0].location(in: self)
            singleTouchStartPoint = loc
            singleTouchLastPoint = loc
            singleTouchStartTime = CACurrentMediaTime()
            singleTouchMoved = false
            let mods = event?.modifierFlags ?? []
            singleTouchIsOrbitModifier = mods.contains(.shift)
                || mods.contains(.command)
                || (event?.buttonMask.contains(.secondary) ?? false)
            if isOneFingerPanning {
                vm.bridge.panEnd()
                isOneFingerPanning = false
            }
        } else {
            isTwoFingerActive = false
            singleTouchIsOrbitModifier = false
            if isOneFingerPanning {
                isOneFingerPanning = false
                vm.bridge.panEnd()
            }
        }
    }

    private func handleDirectTap(at pt: CGPoint) {
        guard let vm = viewModel else { return }
        let now = CACurrentMediaTime()
        let dt = now - lastTapTime
        let dist = hypot(pt.x - lastTapPoint.x, pt.y - lastTapPoint.y)

        if dt < 0.30 && dist < 32.0 {
            pendingSingleTapWork?.cancel()
            lastTapTime = 0
            let (u, v) = normalizedUV(pt)
            vm.bridge.doubleTap(uvX: u, uvY: v)
            vm.refreshSnapshot()
        } else {
            lastTapTime = now
            lastTapPoint = pt
            pendingSingleTapWork?.cancel()
            let (u, v) = normalizedUV(pt)
            let work = DispatchWorkItem { [weak vm] in
                Task { @MainActor in
                    guard let vm else { return }
                    if vm.bridge.tap(uvX: u, uvY: v, enterViewfinder: false) {
                        vm.refreshSnapshot()
                    }
                }
            }
            pendingSingleTapWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.24, execute: work)
        }
    }
}

struct MetalViewportView: UIViewRepresentable {
    @ObservedObject var viewModel: LightFinderViewModel

    func makeCoordinator() -> Coordinator {
        Coordinator(viewModel: viewModel)
    }

    func makeUIView(context: Context) -> LightFinderMetalHostView {
        let view = LightFinderMetalHostView()
        view.viewModel = viewModel
        let coordinator = context.coordinator

        view.onAttachOrResize = { [weak viewModel] layer, pw, ph in
            Task { @MainActor in
                viewModel?.attachMetalLayer(layer, pixelWidth: pw, pixelHeight: ph)
                viewModel?.resizeViewport(pixelWidth: pw, pixelHeight: ph)
            }
        }

        // Indirect trackpad / mouse-wheel 2-finger scroll (iOS Simulator on MacBook & iPadOS trackpad):
        // zooms smoothly toward cursor; horizontal scroll orbits scene.
        let scrollZoom = UIPanGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleTrackpadScroll(_:))
        )
        scrollZoom.allowedScrollTypesMask = .all
        scrollZoom.allowedTouchTypes = []
        scrollZoom.cancelsTouchesInView = false
        scrollZoom.delaysTouchesBegan = false
        scrollZoom.delegate = coordinator
        view.addGestureRecognizer(scrollZoom)

        // Indirect trackpad pinch (numberOfTouches == 0 on macOS Simulator / iPadOS trackpad)
        let indirectPinch = UIPinchGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleIndirectPinch(_:))
        )
        indirectPinch.allowedTouchTypes = []
        indirectPinch.cancelsTouchesInView = false
        indirectPinch.delaysTouchesBegan = false
        indirectPinch.delegate = coordinator
        view.addGestureRecognizer(indirectPinch)

        // Indirect trackpad 2-finger rotate (numberOfTouches == 0 on macOS Simulator / iPadOS trackpad)
        let indirectRotate = UIRotationGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleIndirectRotation(_:))
        )
        indirectRotate.allowedTouchTypes = []
        indirectRotate.cancelsTouchesInView = false
        indirectRotate.delaysTouchesBegan = false
        indirectRotate.delegate = coordinator
        view.addGestureRecognizer(indirectRotate)

        return view
    }

    func updateUIView(_ uiView: LightFinderMetalHostView, context: Context) {
        uiView.viewModel = viewModel
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        let viewModel: LightFinderViewModel
        private var lastScrollTranslation: CGPoint = .zero

        init(viewModel: LightFinderViewModel) {
            self.viewModel = viewModel
        }

        @MainActor
        @objc func handleTrackpadScroll(_ gr: UIPanGestureRecognizer) {
            guard let view = gr.view as? LightFinderMetalHostView else { return }
            let trans = gr.translation(in: view)
            let loc = gr.location(in: view)
            let (u, v) = view.normalizedUV(loc)

            switch gr.state {
            case .began:
                lastScrollTranslation = trans
            case .changed:
                let dx = Float(trans.x - lastScrollTranslation.x)
                let dy = Float(trans.y - lastScrollTranslation.y)
                lastScrollTranslation = trans

                if abs(dy) > 0.1 {
                    let scale = exp(dy * 0.0085)
                    viewModel.bridge.pinchZoomAt(scaleDelta: scale, uvX: u, uvY: v)
                }
                if abs(dx) > abs(dy) * 1.35 && abs(dx) > 0.4 {
                    viewModel.bridge.twoFingerOrbit(dxPx: dx * 0.9, dyPx: 0, rotationDeltaDeg: 0)
                }
                viewModel.refreshSnapshot()
            case .ended, .cancelled, .failed:
                lastScrollTranslation = .zero
            default:
                break
            }
        }

        @MainActor
        @objc func handleIndirectPinch(_ gr: UIPinchGestureRecognizer) {
            guard let view = gr.view as? LightFinderMetalHostView, gr.numberOfTouches == 0 else { return }
            if gr.state == .changed {
                let scale = Float(gr.scale)
                gr.scale = 1.0
                let (u, v) = view.normalizedUV(gr.location(in: view))
                viewModel.bridge.pinchZoomAt(scaleDelta: scale, uvX: u, uvY: v)
                viewModel.refreshSnapshot()
            }
        }

        @MainActor
        @objc func handleIndirectRotation(_ gr: UIRotationGestureRecognizer) {
            guard gr.numberOfTouches == 0 else { return }
            if gr.state == .changed {
                let deg = Float(gr.rotation * 180.0 / .pi)
                gr.rotation = 0
                viewModel.bridge.twoFingerOrbit(dxPx: 0, dyPx: 0, rotationDeltaDeg: deg)
                viewModel.refreshSnapshot()
            }
        }

        func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
        ) -> Bool {
            true
        }
    }
}
