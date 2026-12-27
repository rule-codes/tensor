public import Cardinal
public import Difference
public import Ordinal

extension Tensor {

    public enum Broadcast {}
}

extension Tensor.Broadcast {

    @inlinable
    public static func align<let Rank: Int>(
        _ lhs: Tensor.Shape<Rank>,
        _ rhs: Tensor.Shape<Rank>
    ) throws(Error) -> Tensor.Shape<Rank> {
        var dims = lhs.dims
        for axis in dims.indices where lhs.dims[axis] != rhs.dims[axis] {
            if lhs.dims[axis] == .one {
                dims[axis] = rhs.dims[axis]
            } else if rhs.dims[axis] != .one {
                throw .incompatibleShapes(
                    axis: Cardinal(UInt(bitPattern: axis)),
                    lhs: lhs.dims[axis],
                    rhs: rhs.dims[axis]
                )
            }
        }
        do throws(Tensor.Shape<Rank>.Error) {
            return try Tensor.Shape(dims)
        } catch {
            throw .elementCountOverflow
        }
    }

    @inlinable
    static func shape<let Rank: Int, Element: ~Copyable>(
        _ dims: InlineArray<Rank, Cardinal>,
        of _: Element.Type
    ) throws(Error) -> Tensor.Shape<Rank> {
        let shape: Tensor.Shape<Rank>
        do throws(Tensor.Shape<Rank>.Error) {
            shape = try Tensor.Shape(dims)
        } catch {
            throw .elementCountOverflow
        }
        let bytes = Int(bitPattern: shape.count).multipliedReportingOverflow(by: MemoryLayout<Element>.stride)
        guard !bytes.overflow else { throw .elementCountOverflow }
        return shape
    }
}

extension Tensor.Broadcast {

    @inlinable
    public static func position<let Rank: Int>(
        ofLinearIndex linearIndex: Ordinal,
        in shape: Tensor.Shape<Rank>
    ) -> Tensor.Index.Position<Rank>? {
        guard linearIndex < shape.count else { return nil }
        var positions = InlineArray<Rank, Ordinal>(repeating: .zero)
        var remaining = UInt(bitPattern: Int(bitPattern: linearIndex))
        for axis in positions.indices.reversed() {
            let (quotient, remainder) = remaining.quotientAndRemainder(
                dividingBy: UInt(bitPattern: Int(bitPattern: shape.dims[axis]))
            )
            positions[axis] = Ordinal(remainder)
            remaining = quotient
        }
        return Tensor.Index.Position<Rank>(positions)
    }
}

extension Tensor.Broadcast {

    @inlinable
    public static func strides<let Rank: Int>(
        of shape: Tensor.Shape<Rank>,
        aligned: Tensor.Shape<Rank>
    ) -> Tensor.Strides<Rank> {
        var strides = Tensor.Strides<Rank>(rowMajor: shape)
        for axis in shape.dims.indices where shape.dims[axis] == .one && aligned.dims[axis] != .one {
            strides.values[axis] = .zero
        }
        return strides
    }
}
