public import Cardinal
public import Difference

extension Tensor {

    public struct Strides<let Rank: Int>: Copyable, Sendable {

        public var values: InlineArray<Rank, Difference>

        @inlinable
        public init(_ values: InlineArray<Rank, Difference>) {
            self.values = values
        }
    }
}

extension Tensor.Strides {

    @inlinable
    public init(rowMajor shape: Tensor.Shape<Rank>) {
        self.init(shape, axes: shape.dims.indices.reversed())
    }

    @inlinable
    public init(columnMajor shape: Tensor.Shape<Rank>) {
        self.init(shape, axes: shape.dims.indices)
    }

    @inlinable
    @inline(__always)
    init(_ shape: Tensor.Shape<Rank>, axes: some Swift::Sequence<Int>) {
        var values = InlineArray<Rank, Difference>(repeating: .zero)
        var running: UInt = 1
        for axis in axes {
            values[axis] = .positive(Difference.Magnitude(Cardinal(running)))
            running = running &* UInt(bitPattern: Int(bitPattern: shape.dims[axis]))
        }
        self.init(values)
    }
}

extension Tensor.Strides {

    @inlinable
    var steps: InlineArray<Rank, Int> {
        var steps = InlineArray<Rank, Int>(repeating: 0)
        for axis in steps.indices {
            steps[axis] = Int(bitPattern: values[axis].magnitude.value)
        }
        return steps
    }
}
