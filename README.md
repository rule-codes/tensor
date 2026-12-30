# tensor

Use this package for dense, fixed-rank numeric arrays whose rank is part of the type.

Class: atom.

Licence: AGPL 3.0 only, or the [commercial licence](https://rule.codes/licence), from €2,000 a year.

## Install

- `.package(url: "https://github.com/rule-codes/tensor", branch: "main")`
- `.product(name: "Tensor", package: "tensor")`

Module `Either` here has the same name as the one of pointfreeco/swift-prelude; to use both, write:

`.product(name: "Either", package: "swift-prelude", moduleAliases: ["Either": "PointFreeEither"])`

Module `Storage` here has the same name as the one of supabase/supabase-swift; to use both, write:

`.product(name: "Storage", package: "supabase-swift", moduleAliases: ["Storage": "SupabaseStorage"])`

Module `Tagged` here has the same name as the one of pointfreeco/swift-tagged; to use both, write:

`.product(name: "Tagged", package: "swift-tagged", moduleAliases: ["Tagged": "PointFreeTagged"])`

## Products

- `Tensor` (library)

## Platforms

- macOS 27
- iOS 27
- tvOS 27
- watchOS 27
- visionOS 27

## Interface

### Tensor

- `Tensor` (enum)
- `Tensor.Axis` (enum)
- `Tensor.Axis.Protocol` (typealias)
- `Tensor.Broadcast` (enum)
- `Tensor.Broadcast.Error` (enum)
- `Tensor.Dynamic` (enum)
- `Tensor.Dynamic.Shape` (struct)
- `Tensor.Dynamic.Value` (struct)
- `Tensor.Factorization` (struct)
- `Tensor.Factorization.Error` (enum)
- `Tensor.Index` (enum)
- `Tensor.Index.Error` (enum)
- `Tensor.Index.Position` (struct)
- `Tensor.Layout` (enum)
- `Tensor.Layout.Column` (enum)
- `Tensor.Layout.Protocol` (typealias)
- `Tensor.Layout.Row` (enum)
- `Tensor.Layout.Strided` (enum)
- `Tensor.Named` (struct)
- `Tensor.Reshape` (enum)
- `Tensor.Reshape.Error` (enum)
- `Tensor.Shape` (struct)
- `Tensor.Shape.Error` (enum)
- `Tensor.Slice` (enum)
- `Tensor.Slice.Axis` (enum)
- `Tensor.Slice.Error` (enum)
- `Tensor.Slice.Specification` (struct)
- `Tensor.Strides` (struct)
- `Tensor.Value` (struct)
