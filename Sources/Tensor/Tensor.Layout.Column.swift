extension Tensor.Layout {

    public struct Column: _TensorLayoutProtocol {

        @inlinable
        public init() {}
    }
}

extension Tensor.Layout.Column {

    @inlinable
    public static var tag: String { "Column" }

    @inlinable
    public static var isContiguous: Bool { true }
}

extension Tensor.Layout.Column: Swift.Equatable {}
extension Tensor.Layout.Column: Swift.Hashable {}
