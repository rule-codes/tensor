public import Tensor

extension Tensor.Layout {

    public enum Laws {}
}

extension Tensor.Layout.Laws {

    public static func emptiness<L: Tensor.Layout.`Protocol`>(_ layout: L.Type) -> Bool {
        MemoryLayout<L>.size == 0
    }
}
