public import Cardinal

extension Tensor {

    public struct Shape<let Rank: Int>: Copyable, Sendable {

        public let dims: InlineArray<Rank, Cardinal>

        @inlinable
        public init(_ dims: InlineArray<Rank, Cardinal>) throws(Error) {
            var total = 1
            for axis in dims.indices where dims[axis] != .zero {
                guard let extent = Int(exactly: dims[axis]) else { throw .elementCountOverflow }
                let (product, overflow) = total.multipliedReportingOverflow(by: extent)
                guard !overflow else { throw .elementCountOverflow }
                total = product
            }
            self.dims = dims
        }
    }
}

extension Tensor.Shape {

    @inlinable
    public var count: Cardinal {
        var total: UInt = 1
        for axis in dims.indices {
            total = total &* UInt(bitPattern: Int(bitPattern: dims[axis]))
        }
        return Cardinal(total)
    }
}

extension Tensor.Shape where Rank == 2 {

    @inlinable
    init(transposing shape: Tensor.Shape<2>) {
        self.dims = [shape.dims[1], shape.dims[0]]
    }

    @inlinable
    init<Element>(_ factorization: Tensor.Factorization<Element>) {
        self.dims = [factorization.order, factorization.order]
    }
}

extension Tensor.Shape {

    @inlinable
    func range(along axis: Int) -> Range<Int> {
        0..<Int(bitPattern: dims[axis])
    }
}
