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
    public func linearize(strides: Tensor.Strides<Rank>) -> Difference {
        var total = Difference.zero
        for k in 0..<Rank {
            let stride = strides.values[k]
            let position = UInt(bitPattern: Int(bitPattern: positions[k]))
            let extent = UInt(bitPattern: Int(bitPattern: stride.magnitude.value))
            let (magnitude, overflow) = position.multipliedReportingOverflow(by: extent)
            precondition(!overflow, "Tensor linear offset overflow")
            let component =
                stride.polarity == .negative
                ? Difference.negative(Difference.Magnitude(Cardinal(magnitude)))
                : Difference.positive(Difference.Magnitude(Cardinal(magnitude)))
            do throws(Difference.Error) {
                try total += component
            } catch {
                preconditionFailure("Tensor linear offset overflow")
            }
        }
        return total
    }

    @inlinable
    public func validate(against shape: Tensor.Shape<Rank>) throws(Tensor.Index.Error) {

        for k in 0..<Rank {
            let position = positions[k]
            let bound = shape.dims[k]
            if position >= bound {

                let axisCardinal: Cardinal
                do throws(Cardinal.Error) {
                    axisCardinal = try Cardinal(k)
                } catch {
                    preconditionFailure("k ranges over 0..<Rank, always non-negative: \(error)")
                }
                throw .outOfBounds(
                    axis: axisCardinal,
                    position: position,
                    bound: bound
                )
            }
        }
    }
}
