extension Tensor.Layout {

    public struct Row: _TensorLayoutProtocol {

        @inlinable
        public init() {}
    }
}

extension Tensor.Layout.Row {

    @inlinable
    public static var tag: String { "Row" }

    @inlinable
    public static var isContiguous: Bool { true }
}
