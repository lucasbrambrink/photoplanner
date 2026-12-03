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

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        isMultipleTouchEnabled = true
        configureMetalLayer()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        configureMetalLayer()
    }

    private func configureMetalLayer() {
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.contentsScale = UIScreen.main.scale
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let scale = window?.screen.scale ?? UIScreen.main.scale
        metalLayer.contentsScale = scale
        let pw = max(64, UInt32((bounds.width * scale).rounded()))
        let ph = max(64, UInt32((bounds.height * scale).rounded()))
        metalLayer.drawableSize = CGSize(width: CGFloat(pw), height: CGFloat(ph))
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
        let oneFingerPan = UIPanGestureRecognizer(target: coordinator, action: #selector(Coordinator.handleOneFingerPan(_:)))
        oneFingerPan.minimumNumberOfTouches = 1
        oneFingerPan.maximumNumberOfTouches = 1
        oneFingerPan.delegate = coordinator
        view.addGestureRecognizer(oneFingerPan)

        // 2-finger pan: vertical 3D pitch tilt + horizontal orbit
        let twoFingerPan = UIPanGestureRecognizer(target: coordinator, action: #selector(Coordinator.handleTwoFingerPan(_:)))
        twoFingerPan.minimumNumberOfTouches = 2
        twoFingerPan.maximumNumberOfTouches = 2
        twoFingerPan.delegate = coordinator
        view.addGestureRecognizer(twoFingerPan)

        // Pinch: smooth distance zoom in 3D/2D or focal length zoom in Lens Viewfinder
        let pinch = UIPinchGestureRecognizer(target: coordinator, action: #selector(Coordinator.handlePinch(_:)))
        pinch.delegate = coordinator
        view.addGestureRecognizer(pinch)

        // 2-finger twist: natural compass heading rotation
        let rotate = UIRotationGestureRecognizer(target: coordinator, action: #selector(Coordinator.handleRotation(_:)))
        rotate.delegate = coordinator
        view.addGestureRecognizer(rotate)

        // Double tap: zoom closer to tapped peak
        let doubleTap = UITapGestureRecognizer(target: coordinator, action: #selector(Coordinator.handleDoubleTap(_:)))
        doubleTap.numberOfTapsRequired = 2
        doubleTap.delegate = coordinator
        view.addGestureRecognizer(doubleTap)

        // Single tap: raycast terrain to inspect elevation/sunlight & offer "Drop Tripod"
        let singleTap = UITapGestureRecognizer(target: coordinator, action: #selector(Coordinator.handleSingleTap(_:)))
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
            let loc = gr.location(in: view)
            let (u, v) = normalizedUV(loc, in: view)

            switch gr.state {
            case .began:
                lastPanPoint = loc
                if viewModel.liveCompassEnabled {
                    viewModel.liveCompassEnabled = false
                }
                viewModel.bridge.panBegin(uvX: u, uvY: v)
            case .changed:
                let dx = Float(loc.x - lastPanPoint.x)
                let dy = Float(loc.y - lastPanPoint.y)
                lastPanPoint = loc
                viewModel.bridge.panMove(uvX: u, uvY: v, dxPx: dx, dyPx: dy)
                viewModel.refreshSnapshot()
            case .ended, .cancelled, .failed:
                viewModel.bridge.panEnd()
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
                lastTwoFingerPoint = loc
            case .changed:
                let dx = Float(loc.x - lastTwoFingerPoint.x)
                let dy = Float(loc.y - lastTwoFingerPoint.y)
                lastTwoFingerPoint = loc
                viewModel.bridge.twoFingerOrbit(dxPx: dx, dyPx: dy, rotationDeltaDeg: 0)
                viewModel.refreshSnapshot()
            default:
                break
            }
        }

        @MainActor
        @objc func handlePinch(_ gr: UIPinchGestureRecognizer) {
            if gr.state == .changed {
                let scale = Float(gr.scale)
                gr.scale = 1.0
                viewModel.bridge.pinchZoom(scaleDelta: scale)
                viewModel.refreshSnapshot()
            }
        }

        @MainActor
        @objc func handleRotation(_ gr: UIRotationGestureRecognizer) {
            if gr.state == .changed {
                let deg = Float(gr.rotation * 180.0 / .pi)
                gr.rotation = 0
                viewModel.bridge.twoFingerOrbit(dxPx: 0, dyPx: 0, rotationDeltaDeg: deg)
                viewModel.refreshSnapshot()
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

        // Allow simultaneous pinch + rotation + 2-finger tilt like Apple Maps
        func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
        ) -> Bool {
            let isTwoFingerA = (gestureRecognizer is UIPinchGestureRecognizer)
                || (gestureRecognizer is UIRotationGestureRecognizer)
                || ((gestureRecognizer as? UIPanGestureRecognizer)?.minimumNumberOfTouches == 2)
            let isTwoFingerB = (otherGestureRecognizer is UIPinchGestureRecognizer)
                || (otherGestureRecognizer is UIRotationGestureRecognizer)
                || ((otherGestureRecognizer as? UIPanGestureRecognizer)?.minimumNumberOfTouches == 2)
            return isTwoFingerA && isTwoFingerB
        }
    }
}
