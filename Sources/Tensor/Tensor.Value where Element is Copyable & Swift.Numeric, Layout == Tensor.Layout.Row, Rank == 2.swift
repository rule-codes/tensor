public import Cardinal

extension Tensor.Value
where
    Element: Copyable & Swift::Numeric,
    Layout == Tensor.Layout.Row,
    Rank == 2
{

    @inlinable
    public func multiplied(
        by other: borrowing Tensor.Value<Element, 2, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 2, Tensor.Layout.Row> {
        guard _shape.dims[1] == other._shape.dims[0] else {
            throw .incompatibleShapes(axis: .one, lhs: _shape.dims[1], rhs: other._shape.dims[0])
        }
        let steps = _strides.steps
        let otherSteps = other._strides.steps
        return Tensor.Value(
            products: try Tensor.Broadcast.shape([_shape.dims[0], other._shape.dims[1]], of: Element.self),
            batches: 0..<1,
            rows: _shape.range(along: 0),
            columns: other._shape.range(along: 1),
            terms: _shape.range(along: 1),
            left: { _, row, term in element(offset: row &* steps[0] &+ term &* steps[1]) },
            right: { _, term, column in other.element(offset: term &* otherSteps[0] &+ column &* otherSteps[1]) }
        )
    }

    @inlinable
    public func multiplied(
        by vector: borrowing Tensor.Value<Element, 1, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 1, Tensor.Layout.Row> {
        guard _shape.dims[1] == vector._shape.dims[0] else {
            throw .incompatibleShapes(axis: .one, lhs: _shape.dims[1], rhs: vector._shape.dims[0])
        }
        let steps = _strides.steps
        let vectorSteps = vector._strides.steps
        return Tensor.Value<Element, 1, Tensor.Layout.Row>(
            products: try Tensor.Broadcast.shape([_shape.dims[0]], of: Element.self),
            batches: 0..<1,
            rows: _shape.range(along: 0),
            columns: 0..<1,
            terms: _shape.range(along: 1),
            left: { _, row, term in element(offset: row &* steps[0] &+ term &* steps[1]) },
            right: { _, term, _ in vector.element(offset: term &* vectorSteps[0]) }
        )
    }
}
