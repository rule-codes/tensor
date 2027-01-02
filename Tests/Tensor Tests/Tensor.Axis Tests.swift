import Cardinal
import Tensor
import Tensor_Test_Support
import Testing

@Suite
struct `Tensor.Axis Tests` {

    @Test
    func `an axis keeps its size`() {
        #expect(Tensor.Axis.Laws.constancy(Depth.self))
    }
}

private enum Depth: Tensor.Axis.`Protocol` {
    static var size: Cardinal { 4 }
}
