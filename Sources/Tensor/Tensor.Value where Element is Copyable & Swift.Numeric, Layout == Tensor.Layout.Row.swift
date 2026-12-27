public import Buffer
public import Buffer_Linear
public import Cardinal
public import Memory
public import Storage

extension Tensor.Value
where
    Element: Copyable & Swift::Numeric,
    Layout == Tensor.Layout.Row
{

    @inlinable
    init(
        products shape: Tensor.Shape<Rank>,
        batches: Range<Int>,
        rows: Range<Int>,
        columns: Range<Int>,
        terms: Range<Int>,
        left: (_ batch: Int, _ row: Int, _ term: Int) -> Element,
        right: (_ batch: Int, _ term: Int, _ column: Int) -> Element
    ) {
        var storage = Self.storage(for: shape)
        if shape.count != .zero {
            for batch in batches {
                for row in rows {
                    for column in columns {
                        var total = Element.zero
                        for term in terms {
                            total += left(batch, row, term) * right(batch, term, column)
                        }
                        storage.append(total)
                    }
                }
            }
        }
        self.init(rowMajor: shape, storage: storage)
    }

    @inlinable
    public func multiplying(
        elementWise other: borrowing Tensor.Value<Element, Rank, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        try combined(with: other) { $0 * $1 }
    }

    @inlinable
    public func scaled(by scalar: Element) -> Tensor.Value<Element, Rank, Tensor.Layout.Row> {
        var storage = Self.storage(for: _shape)
        self._storage.forEach { element in
            storage.append(element * scalar)
        }
        return Tensor.Value(shape: _shape, strides: _strides, storage: storage)
    }

    @inlinable
    public func product() -> Element {
        var total: Element = 1
        self._storage.forEach { element in
            total *= element
        }
        return total
    }
}
