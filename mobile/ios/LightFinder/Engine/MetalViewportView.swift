import QuartzCore
import SwiftUI
import UIKit

/// Native `CAMetalLayer`-backed UIView hosting `pp-mobile-core`'s `wgpu` 3D engine directly on Apple Metal.
final class LightFinderMetalHostView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }

    var metalLayer: CAMetalLayer {
        guard let layer = self.layer as? CAMetalLayer else {
            fatalError("Expected CAMetalLayer backing LightFinderMetalHostView")
        }
        return layer
    }

    var onAttachOrResize: ((CAMetalLayer, UInt32, UInt32) -> Void)?
    private var lastPixelSize: (UInt32, UInt32) = (0, 0)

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
}

struct MetalViewportView: UIViewRepresentable {
    @ObservedObject var viewModel: LightFinderViewModel

    func makeCoordinator() -> Coordinator {
        Coordinator(viewModel: viewModel)
    }

    func makeUIView(context: Context) -> LightFinderMetalHostView {
        let view = LightFinderMetalHostView()
        let coordinator = context.coordinator

        view.onAttachOrResize = { [weak viewModel] layer, pw, ph in
            Task { @MainActor in
                viewModel?.attachMetalLayer(layer, pixelWidth: pw, pixelHeight: ph)
                viewModel?.resizeViewport(pixelWidth: pw, pixelHeight: ph)
            }
        }

        // 1-finger pan: true 1:1 ground-locked drag in 3D/2D, look-around in Lens Viewfinder
        let oneFingerPan = UIPanGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleOneFingerPan(_:))
        )
        oneFingerPan.minimumNumberOfTouches = 1
        oneFingerPan.maximumNumberOfTouches = 1
        oneFingerPan.allowedTouchTypes = [NSNumber(value: UITouch.TouchType.direct.rawValue)]
        oneFingerPan.delegate = coordinator
        view.addGestureRecognizer(oneFingerPan)

        // 2-finger pan: vertical 3D pitch tilt + horizontal orbit
        let twoFingerPan = UIPanGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleTwoFingerPan(_:))
        )
        twoFingerPan.minimumNumberOfTouches = 2
        twoFingerPan.maximumNumberOfTouches = 2
        twoFingerPan.allowedTouchTypes = [NSNumber(value: UITouch.TouchType.direct.rawValue)]
        twoFingerPan.delegate = coordinator
        view.addGestureRecognizer(twoFingerPan)

        // 2-finger trackpad scroll / mouse wheel (iOS Simulator on MacBook & iPadOS trackpad):
        // zooms smoothly directly toward the cursor position!
        let scrollZoom = UIPanGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleTrackpadScroll(_:))
        )
        scrollZoom.allowedScrollTypesMask = .all
        scrollZoom.allowedTouchTypes = []
        scrollZoom.delegate = coordinator
        view.addGestureRecognizer(scrollZoom)

        // 2-finger pinch: cursor/pinch-center anchored zoom (3D/2D distance or Lens focal length)
        let pinch = UIPinchGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handlePinch(_:))
        )
        pinch.delegate = coordinator
        view.addGestureRecognizer(pinch)

        // 2-finger twist: rotates 3D/2D scene smoothly simultaneously with pinch
        let rotate = UIRotationGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleRotation(_:))
        )
        rotate.delegate = coordinator
        view.addGestureRecognizer(rotate)

        // Double tap: zoom closer to tapped peak
        let doubleTap = UITapGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleDoubleTap(_:))
        )
        doubleTap.numberOfTapsRequired = 2
        doubleTap.delegate = coordinator
        view.addGestureRecognizer(doubleTap)

        // Single tap: raycast terrain to inspect elevation/sunlight & offer "Drop Tripod"
        let singleTap = UITapGestureRecognizer(
            target: coordinator,
            action: #selector(Coordinator.handleSingleTap(_:))
        )
        singleTap.numberOfTapsRequired = 1
        singleTap.require(toFail: doubleTap)
        singleTap.delegate = coordinator
        view.addGestureRecognizer(singleTap)

        return view
    }

    func updateUIView(_ uiView: LightFinderMetalHostView, context: Context) {}

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        let viewModel: LightFinderViewModel
        private var lastPanPoint: CGPoint = .zero
        private var lastTwoFingerPoint: CGPoint = .zero
        private var lastScrollTranslation: CGPoint = .zero
        private var activeTwoFingerCount: Int = 0
        private var isOneFingerPanning: Bool = false

        init(viewModel: LightFinderViewModel) {
            self.viewModel = viewModel
        }

        private func normalizedUV(_ pt: CGPoint, in view: UIView) -> (Float, Float) {
            let w = max(1.0, view.bounds.width)
            let h = max(1.0, view.bounds.height)
            let u = Float(min(max(pt.x / w, 0.0), 1.0))
            let v = Float(min(max(pt.y / h, 0.0), 1.0))
            return (u, v)
        }

        @MainActor
        @objc func handleOneFingerPan(_ gr: UIPanGestureRecognizer) {
            guard let view = gr.view else { return }

            // Yield immediately if a 2-finger pinch/rotate/tilt starts or a second finger lands
            if gr.numberOfTouches > 1 || activeTwoFingerCount > 0 {
                if isOneFingerPanning {
                    isOneFingerPanning = false
                    viewModel.bridge.panEnd()
                }
                return
            }

            let loc = gr.location(in: view)
            let (u, v) = normalizedUV(loc, in: view)

            switch gr.state {
            case .began:
                isOneFingerPanning = true
                lastPanPoint = loc
                if viewModel.liveCompassEnabled {
                    viewModel.liveCompassEnabled = false
                }
                viewModel.bridge.panBegin(uvX: u, uvY: v)
            case .changed:
                if !isOneFingerPanning {
                    isOneFingerPanning = true
                    lastPanPoint = loc
                    viewModel.bridge.panBegin(uvX: u, uvY: v)
                    return
                }
                let dx = Float(loc.x - lastPanPoint.x)
                let dy = Float(loc.y - lastPanPoint.y)
                lastPanPoint = loc
                viewModel.bridge.panMove(uvX: u, uvY: v, dxPx: dx, dyPx: dy)
                viewModel.refreshSnapshot()
            case .ended, .cancelled, .failed:
                if isOneFingerPanning {
                    isOneFingerPanning = false
                    viewModel.bridge.panEnd()
                }
            default:
                break
            }
        }

        @MainActor
        @objc func handleTwoFingerPan(_ gr: UIPanGestureRecognizer) {
            guard let view = gr.view else { return }
            let loc = gr.location(in: view)
            switch gr.state {
            case .began:
                activeTwoFingerCount += 1
                if isOneFingerPanning {
                    isOneFingerPanning = false
                    viewModel.bridge.panEnd()
                }
                lastTwoFingerPoint = loc
            case .changed:
                guard gr.numberOfTouches >= 2 else { return }
                let dx = Float(loc.x - lastTwoFingerPoint.x)
                let dy = Float(loc.y - lastTwoFingerPoint.y)
                lastTwoFingerPoint = loc
                viewModel.bridge.twoFingerOrbit(dxPx: dx, dyPx: dy, rotationDeltaDeg: 0)
                viewModel.refreshSnapshot()
            case .ended, .cancelled, .failed:
                activeTwoFingerCount = max(0, activeTwoFingerCount - 1)
            default:
                break
            }
        }

        @MainActor
        @objc func handleTrackpadScroll(_ gr: UIPanGestureRecognizer) {
            guard let view = gr.view else { return }
            let trans = gr.translation(in: view)
            let loc = gr.location(in: view)
            let (u, v) = normalizedUV(loc, in: view)

            switch gr.state {
            case .began:
                lastScrollTranslation = trans
            case .changed:
                let dx = Float(trans.x - lastScrollTranslation.x)
                let dy = Float(trans.y - lastScrollTranslation.y)
                lastScrollTranslation = trans

                // Two-finger vertical scroll on trackpad zooms directly toward the cursor!
                if abs(dy) > 0.1 {
                    let scale = exp(dy * 0.0085)
                    viewModel.bridge.pinchZoomAt(scaleDelta: scale, uvX: u, uvY: v)
                }
                // Horizontal trackpad scroll rotates the scene gently when moving mostly sideways
                if abs(dx) > abs(dy) * 1.4 && abs(dx) > 0.5 {
                    viewModel.bridge.twoFingerOrbit(dxPx: dx * 0.85, dyPx: 0, rotationDeltaDeg: 0)
                }
                viewModel.refreshSnapshot()
            case .ended, .cancelled, .failed:
                lastScrollTranslation = .zero
            default:
                break
            }
        }

        @MainActor
        @objc func handlePinch(_ gr: UIPinchGestureRecognizer) {
            guard let view = gr.view else { return }
            switch gr.state {
            case .began:
                activeTwoFingerCount += 1
                if isOneFingerPanning {
                    isOneFingerPanning = false
                    viewModel.bridge.panEnd()
                }
            case .changed:
                let scale = Float(gr.scale)
                gr.scale = 1.0
                let (u, v) = normalizedUV(gr.location(in: view), in: view)
                viewModel.bridge.pinchZoomAt(scaleDelta: scale, uvX: u, uvY: v)
                viewModel.refreshSnapshot()
            case .ended, .cancelled, .failed:
                activeTwoFingerCount = max(0, activeTwoFingerCount - 1)
            default:
                break
            }
        }

        @MainActor
        @objc func handleRotation(_ gr: UIRotationGestureRecognizer) {
            switch gr.state {
            case .began:
                activeTwoFingerCount += 1
                if isOneFingerPanning {
                    isOneFingerPanning = false
                    viewModel.bridge.panEnd()
                }
            case .changed:
                let deg = Float(gr.rotation * 180.0 / .pi)
                gr.rotation = 0
                viewModel.bridge.twoFingerOrbit(dxPx: 0, dyPx: 0, rotationDeltaDeg: deg)
                viewModel.refreshSnapshot()
            case .ended, .cancelled, .failed:
                activeTwoFingerCount = max(0, activeTwoFingerCount - 1)
            default:
                break
            }
        }

        @MainActor
        @objc func handleSingleTap(_ gr: UITapGestureRecognizer) {
            guard let view = gr.view, gr.state == .ended else { return }
            let (u, v) = normalizedUV(gr.location(in: view), in: view)
            if viewModel.bridge.tap(uvX: u, uvY: v, enterViewfinder: false) {
                viewModel.refreshSnapshot()
            }
        }

        @MainActor
        @objc func handleDoubleTap(_ gr: UITapGestureRecognizer) {
            guard let view = gr.view, gr.state == .ended else { return }
            let (u, v) = normalizedUV(gr.location(in: view), in: view)
            viewModel.bridge.doubleTap(uvX: u, uvY: v)
            viewModel.refreshSnapshot()
        }

        // Allow simultaneous pinch + rotation + 2-finger pan, and never let 1-finger pan block 2-finger gestures
        func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
        ) -> Bool {
            if gestureRecognizer is UITapGestureRecognizer || otherGestureRecognizer is UITapGestureRecognizer {
                return false
            }
            return true
        }
    }
}
