public import Cardinal

extension Tensor.Value
where
    Element: Copyable & Swift::Numeric,
    Layout == Tensor.Layout.Row,
    Rank == 3
{

    @inlinable
    public func multiplied(
        batchedBy other: borrowing Tensor.Value<Element, 3, Layout>
    ) throws(Tensor.Broadcast.Error) -> Tensor.Value<Element, 3, Tensor.Layout.Row> {
        guard _shape.dims[0] == other._shape.dims[0] else {
            throw .incompatibleShapes(axis: .zero, lhs: _shape.dims[0], rhs: other._shape.dims[0])
        }
        guard _shape.dims[2] == other._shape.dims[1] else {
            throw .incompatibleShapes(axis: 2, lhs: _shape.dims[2], rhs: other._shape.dims[1])
        }
        let steps = _strides.steps
        let otherSteps = other._strides.steps
        return Tensor.Value(
            products: try Tensor.Broadcast.shape(
                [_shape.dims[0], _shape.dims[1], other._shape.dims[2]],
                of: Element.self
            ),
            batches: _shape.range(along: 0),
            rows: _shape.range(along: 1),
            columns: other._shape.range(along: 2),
            terms: _shape.range(along: 2),
            left: { batch, row, term in
                element(offset: batch &* steps[0] &+ row &* steps[1] &+ term &* steps[2])
            },
            right: { batch, term, column in
                other.element(offset: batch &* otherSteps[0] &+ term &* otherSteps[1] &+ column &* otherSteps[2])
            }
        )
    }
}
