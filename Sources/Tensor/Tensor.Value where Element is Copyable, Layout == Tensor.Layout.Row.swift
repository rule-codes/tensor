public import Buffer
public import Buffer_Linear
public import Cardinal
public import Memory
public import Storage

extension Tensor.Value
where
    Element: Copyable,
    Layout == Tensor.Layout.Row
{

    @inlinable
    public init(
        shape: Tensor.Shape<Rank>,
        elements: [Element]
    ) throws(Tensor.Shape<Rank>.Error) {
        let actual = Cardinal(UInt(elements.count))
        guard shape.count == actual else {
            throw .elementCountMismatch(expected: shape.count, actual: actual)
        }
        var storage = Self.storage(for: shape)
        for element in elements {
            Self.append(element, to: &storage)
        }
        self.init(rowMajor: shape, storage: storage)
    }

    @inlinable
    func combined(
        with other: borrowing Tensor.Value<Element, Rank, Layout>,
        _ combine: (Element, Element) -> Element
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        let aligned = try Tensor.Broadcast.shape(Tensor.Broadcast.align(_shape, other._shape).dims, of: Element.self)
        var storage = Self.storage(for: aligned)
        let offsets = zip(
            Tensor.Shape.Walk(aligned, strides: Tensor.Broadcast.strides(of: _shape, aligned: aligned)),
            Tensor.Shape.Walk(aligned, strides: Tensor.Broadcast.strides(of: other._shape, aligned: aligned))
        )
        for (offset, otherOffset) in offsets {
            Self.append(combine(element(offset: offset), other.element(offset: otherOffset)), to: &storage)
        }
        return Tensor.Value(rowMajor: aligned, storage: storage)
    }
}
