# ivacore-core

Blind source separation by independent vector analysis (IVA) in Rust: from an M-microphone
recording, recover the speech of up to M speakers without training data or knowledge of the room.
Batch and block-online processing; depends only on `num-complex` and `realfft`.

This is the core of [ivacore](https://github.com/Kimitea/ivacore), which also has a NumPy
reference implementation, a Python package, a command line tool and a PyTorch version. The Rust
functions mirror the NumPy ones, and the tests check that both give the same results
([consistency table](https://github.com/Kimitea/ivacore/blob/main/docs/consistency.md)).

```rust
use ivacore_core::{separate, EstimateOptions, StftConfig};

// x: interleaved samples [sample][channel] of a 2-channel recording at 16 kHz
let x: Vec<f64> = (0..2 * 32000).map(|i| ((i * 7919) % 1000) as f64 / 1000.0 - 0.5).collect();
let y = separate(&x, 2, StftConfig::default(), EstimateOptions::default()).unwrap();
assert_eq!(y.len(), x.len()); // [sample][source]: each source's image at microphone 0
```

Methods, results and limitations: the [ivacore README](https://github.com/Kimitea/ivacore#readme).
License: Apache-2.0.
