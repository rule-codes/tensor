public import Buffer
public import Buffer_Linear
public import Cardinal
public import Index
public import Memory
public import Ordinal
public import Storage
public import Tagged

extension Tensor.Value where Element: Copyable {

    @inlinable
    func element(offset: Int) -> Element {
        _storage[Index<Element>(_unchecked: Ordinal(UInt(bitPattern: offset)))]
    }

    @inlinable
    public func map<NewElement: Copyable, E: Swift::Error>(
        _ transform: (Element) throws(E) -> NewElement
    ) throws(E) -> Tensor.Value<NewElement, Rank, Tensor.Layout.Row> {
        var storage = Tensor.Value<NewElement, Rank, Tensor.Layout.Row>.storage(for: _shape)
        for offset in Tensor.Shape.Walk(_shape, strides: _strides) {
            Tensor.Value<NewElement, Rank, Tensor.Layout.Row>.append(try transform(element(offset: offset)), to: &storage)
        }
        return Tensor.Value<NewElement, Rank, Tensor.Layout.Row>(rowMajor: _shape, storage: storage)
    }

    @inlinable
    public func reshape<let NewRank: Int>(
        to newShape: Tensor.Shape<NewRank>
    ) throws(Tensor.Reshape.Error) -> Tensor.Value<Element, NewRank, Tensor.Layout.Row> {
        guard _shape.count == newShape.count else {
            throw .productNotPreserved(from: _shape.count, to: newShape.count)
        }
        var storage = Tensor.Value<Element, NewRank, Tensor.Layout.Row>.storage(for: newShape)
        for offset in Tensor.Shape.Walk(_shape, strides: _strides) {
            Tensor.Value<Element, NewRank, Tensor.Layout.Row>.append(element(offset: offset), to: &storage)
        }
        return Tensor.Value<Element, NewRank, Tensor.Layout.Row>(rowMajor: newShape, storage: storage)
    }

    @inlinable
    public func element(
        at position: Tensor.Index.Position<Rank>
    ) throws(Tensor.Index.Error) -> Element {
        try position.validate(against: _shape)
        let steps = _strides.steps
        var offset = 0
        for axis in steps.indices {
            offset &+= Int(bitPattern: position.positions[axis]) &* steps[axis]
        }
        return element(offset: offset)
    }

    @inlinable
    public func transposed() -> Tensor.Value<Element, Rank, Tensor.Layout.Strided>
    where Rank == 2 {
        let shape = Tensor.Shape(transposing: _shape)
        let strides = Tensor.Strides<2>([_strides.values[1], _strides.values[0]])
        var storage = Self.storage(for: shape)
        for offset in Tensor.Shape.Walk(shape, strides: strides) {
            Self.append(element(offset: offset), to: &storage)
        }
        return Tensor.Value<Element, 2, Tensor.Layout.Strided>(rowMajor: shape, storage: storage)
    }
}
