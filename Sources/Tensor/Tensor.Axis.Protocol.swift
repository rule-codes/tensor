public import Cardinal

public protocol _TensorAxisProtocol {

    static var size: Cardinal { get }
}

extension Tensor.Axis {

    public typealias `Protocol` = _TensorAxisProtocol
}

extension _TensorAxisProtocol {

    @inlinable
    static func count(into rank: inout Int) {
        rank &+= 1
    }
}
