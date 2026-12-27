public import Cardinal
public import Difference
public import Ordinal
public import Polarity

extension Tensor.Index {

    public struct Position<let Rank: Int>: Copyable, Sendable {

        public var positions: InlineArray<Rank, Ordinal>

        @inlinable
        public init(_ positions: InlineArray<Rank, Ordinal>) {
            self.positions = positions
        }
    }
}

extension Tensor.Index.Position {

    @inlinable
    public func linearize(strides: Tensor.Strides<Rank>) throws(Difference.Error) -> Difference {
        var total = Difference.zero
        for axis in positions.indices {
            let stride = strides.values[axis]
            let position = UInt(bitPattern: Int(bitPattern: positions[axis]))
            let (magnitude, overflow) = position.multipliedReportingOverflow(
                by: UInt(bitPattern: Int(bitPattern: stride.magnitude.value))
            )
            guard !overflow else { throw .overflow }
            try total +=
                stride.polarity == .negative
                ? Difference.negative(Difference.Magnitude(Cardinal(magnitude)))
                : Difference.positive(Difference.Magnitude(Cardinal(magnitude)))
        }
        return total
    }

    @inlinable
    public func validate(against shape: Tensor.Shape<Rank>) throws(Tensor.Index.Error) {
        for axis in positions.indices where positions[axis] >= shape.dims[axis] {
            throw .outOfBounds(
                axis: Cardinal(UInt(bitPattern: axis)),
                position: positions[axis],
                bound: shape.dims[axis]
            )
        }
    }
}
