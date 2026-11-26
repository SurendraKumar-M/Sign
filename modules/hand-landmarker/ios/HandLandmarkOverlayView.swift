import UIKit

final class HandLandmarkOverlayView: UIView {
  private var hands: [[CGPoint]] = []
  private var imageSize = CGSize(width: 1, height: 1)
  private var mirrored = false
  var debugMode = false {
    didSet { setNeedsDisplay() }
  }

  override init(frame: CGRect) {
    super.init(frame: frame)
    backgroundColor = .clear
    isUserInteractionEnabled = false
    contentMode = .redraw
  }

  required init?(coder: NSCoder) {
    fatalError("init(coder:) has not been implemented")
  }

  func update(hands: [[CGPoint]], imageSize: CGSize, mirrored: Bool) {
    self.hands = hands
    self.imageSize = CGSize(
      width: max(imageSize.width, 1),
      height: max(imageSize.height, 1)
    )
    self.mirrored = mirrored
    setNeedsDisplay()
  }

  func clear() {
    hands = []
    setNeedsDisplay()
  }

  override func draw(_ rect: CGRect) {
    guard debugMode, bounds.width > 0, bounds.height > 0,
          let context = UIGraphicsGetCurrentContext() else {
      return
    }

    let scale = max(bounds.width / imageSize.width, bounds.height / imageSize.height)
    let scaledWidth = imageSize.width * scale
    let scaledHeight = imageSize.height * scale
    let offsetX = (bounds.width - scaledWidth) / 2
    let offsetY = (bounds.height - scaledHeight) / 2

    context.setStrokeColor(UIColor.systemTeal.cgColor)
    context.setLineWidth(3)
    context.setLineCap(.round)
    context.setFillColor(UIColor.white.cgColor)

    for hand in hands {
      let points = hand.map { point -> CGPoint in
        let x = mirrored ? 1 - point.x : point.x
        return CGPoint(
          x: offsetX + x * scaledWidth,
          y: offsetY + point.y * scaledHeight
        )
      }

      for (start, end) in Self.connections where start < points.count && end < points.count {
        context.move(to: points[start])
        context.addLine(to: points[end])
      }
      context.strokePath()

      for point in points {
        context.fillEllipse(in: CGRect(x: point.x - 4, y: point.y - 4, width: 8, height: 8))
      }
    }
  }

  private static let connections: [(Int, Int)] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
  ]
}
