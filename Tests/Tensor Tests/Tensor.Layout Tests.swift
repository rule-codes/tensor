import Tensor
import Tensor_Test_Support
import Testing

@Suite
struct `Tensor.Layout Tests` {

    @Test
    func `a layout holds no data`() {
        #expect(Tensor.Layout.Laws.emptiness(Tensor.Layout.Row.self))
        #expect(Tensor.Layout.Laws.emptiness(Tensor.Layout.Column.self))
        #expect(Tensor.Layout.Laws.emptiness(Tensor.Layout.Strided.self))
    }
}
