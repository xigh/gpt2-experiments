# Time Profiler Summary

- samples: 145
- top_n: 30

## Top leaf frames (all binaries)

| function | samples | percent |
|---|---:|---:|
| `<unknown>` | 62 | 42.76% |
| `tanhf` | 9 | 6.21% |
| `_$LT$usize$u20$as$u20$core..slice..index..SliceIndex$LT$$u5b$T$u5d$$GT$$GT$::index::hc148c5b7e2643baa` | 8 | 5.52% |
| `gpt2_rs::tensor::matmul::h4869539ef818e447` | 7 | 4.83% |
| `core::cmp::impls::_$LT$impl$u20$core..cmp..PartialOrd$u20$for$u20$usize$GT$::lt::hd2cf7ef6f74a8c7a` | 6 | 4.14% |
| `gpt2_rs::mlp::MLP::forward::h480cfb794725d2ff` | 3 | 2.07% |
| `_$LT$f32$u20$as$u20$core..iter..traits..accum..Sum$GT$::sum::_$u7b$$u7b$closure$u7d$$u7d$::h4ad499b411c5bdaf` | 3 | 2.07% |
| `gpt2_rs::attention::MultiHeadAttention::compute_attention_scores::h0b0ae56c3093c2cb` | 3 | 2.07% |
| `gpt2_rs::attention::MultiHeadAttention::apply_attention::hc1aa80535cdf4ea2` | 3 | 2.07% |
| `_$LT$core..hash..sip..Hasher$LT$S$GT$$u20$as$u20$core..hash..Hasher$GT$::write::h98cad0b42283e8b7` | 2 | 1.38% |
| `gpt2_rs::tensor::transpose::h661f97b0c6027800` | 2 | 1.38% |
| `_$LT$usize$u20$as$u20$core..slice..index..SliceIndex$LT$$u5b$T$u5d$$GT$$GT$::index_mut::hee6c6592c1b7756b` | 2 | 1.38% |
| `gpt2_rs::tensor::gelu::h96a34f2af5af484f` | 2 | 1.38% |
| `_platform_memmove` | 2 | 1.38% |
| `dyld4::PrebuiltLoader::dependent(dyld4::RuntimeState const&, unsigned int, mach_o::LinkedDylibAttributes*) const` | 1 | 0.69% |
| `_libc_fork_init` | 1 | 0.69% |
| `read` | 1 | 0.69% |
| `_free` | 1 | 0.69% |
| `core::ptr::write::h376a830f803d2fd9` | 1 | 0.69% |
| `gpt2_rs::loader::ModelLoader::load_tensor::h4c5d0d4d59a799b9` | 1 | 0.69% |
| `alloc::raw_vec::RawVecInner$LT$A$GT$::capacity::hecd3b8d78225779c` | 1 | 0.69% |
| `core::result::Result$LT$$RF$T$C$E$GT$::copied::hcd05757e6cd732e9` | 1 | 0.69% |
| `alloc::vec::Vec$LT$T$C$A$GT$::push_mut::hb8c454fc3b072fa3` | 1 | 0.69% |
| `_kernelrpc_mach_vm_deallocate_trap` | 1 | 0.69% |
| `_$LT$serde_json..read..StrRead$u20$as$u20$serde_json..read..Read$GT$::parse_str::he1a4033666e02ff0` | 1 | 0.69% |
| `hashbrown::raw::RawTable$LT$T$C$A$GT$::reserve_rehash::h4abe27614ca80dbd` | 1 | 0.69% |
| `serde_json::read::parse_unicode_escape::h149493d845bf2ce4` | 1 | 0.69% |
| `hashbrown::raw::RawTable$LT$T$C$A$GT$::reserve_rehash::h5de75ffb7b73a045` | 1 | 0.69% |
| `hashbrown::raw::RawTableInner::find_or_find_insert_slot_inner::h48ac745ed268dd48` | 1 | 0.69% |
| `hashbrown::map::HashMap$LT$K$C$V$C$S$C$A$GT$::insert::h85fa3cb53acf0672` | 1 | 0.69% |

## Top leaf frames (gpt2-rs only)

| function | samples | percent |
|---|---:|---:|
| `alloc::alloc::dealloc::h47382ebfc11245bc` | 9 | 6.21% |
| `_$LT$usize$u20$as$u20$core..slice..index..SliceIndex$LT$$u5b$T$u5d$$GT$$GT$::index::hc148c5b7e2643baa` | 8 | 5.52% |
| `gpt2_rs::tensor::matmul::h4869539ef818e447` | 7 | 4.83% |
| `core::cmp::impls::_$LT$impl$u20$core..cmp..PartialOrd$u20$for$u20$usize$GT$::lt::hd2cf7ef6f74a8c7a` | 6 | 4.14% |
| `gpt2_rs::mlp::MLP::forward::h480cfb794725d2ff` | 5 | 3.45% |
| `alloc::alloc::alloc_zeroed::heaab44c3c749d40a` | 5 | 3.45% |
| `gpt2_rs::loader::ModelLoader::load_transformer_layer::hf91127f83381e360` | 4 | 2.76% |
| `gpt2_rs::attention::MultiHeadAttention::merge_and_project::h951c959b4607f504` | 3 | 2.07% |
| `gpt2_rs::attention::MultiHeadAttention::project_qkv::h9e5956137396d624` | 3 | 2.07% |
| `core::ptr::copy_nonoverlapping::h84c92f70ed2f2456` | 3 | 2.07% |
| `_$LT$f32$u20$as$u20$core..iter..traits..accum..Sum$GT$::sum::_$u7b$$u7b$closure$u7d$$u7d$::h4ad499b411c5bdaf` | 3 | 2.07% |
| `gpt2_rs::attention::MultiHeadAttention::compute_attention_scores::h0b0ae56c3093c2cb` | 3 | 2.07% |
| `gpt2_rs::attention::MultiHeadAttention::apply_attention::hc1aa80535cdf4ea2` | 3 | 2.07% |
| `_$LT$core..hash..sip..Hasher$LT$S$GT$$u20$as$u20$core..hash..Hasher$GT$::write::h98cad0b42283e8b7` | 2 | 1.38% |
| `gpt2_rs::tensor::transpose::h661f97b0c6027800` | 2 | 1.38% |
| `_$LT$usize$u20$as$u20$core..slice..index..SliceIndex$LT$$u5b$T$u5d$$GT$$GT$::index_mut::hee6c6592c1b7756b` | 2 | 1.38% |
| `gpt2_rs::model::GPT2Model::language_modeling_head::h6cb063b31fee697f` | 2 | 1.38% |
| `gpt2_rs::tensor::gelu::h96a34f2af5af484f` | 2 | 1.38% |
| `core::ptr::drop_in_place$LT$gpt2_rs..layer..TransformerLayer$GT$::hb0e6d2a1e49404d2` | 2 | 1.38% |
| `std::fs::read_to_string::inner::hd22ed058afa204c2` | 1 | 0.69% |
| `std::fs::read::inner::hc6edd805574e415d` | 1 | 0.69% |
| `core::ptr::write::h376a830f803d2fd9` | 1 | 0.69% |
| `gpt2_rs::loader::ModelLoader::load_tensor::h4c5d0d4d59a799b9` | 1 | 0.69% |
| `alloc::raw_vec::RawVecInner$LT$A$GT$::capacity::hecd3b8d78225779c` | 1 | 0.69% |
| `core::result::Result$LT$$RF$T$C$E$GT$::copied::hcd05757e6cd732e9` | 1 | 0.69% |
| `alloc::vec::Vec$LT$T$C$A$GT$::push_mut::hb8c454fc3b072fa3` | 1 | 0.69% |
| `gpt2_rs::loader::ModelLoader::load_gpt2_with_config::h517b9d2403597c68` | 1 | 0.69% |
| `std::fs::read_to_string::hfe282f33505c1a97` | 1 | 0.69% |
| `_$LT$serde_json..read..StrRead$u20$as$u20$serde_json..read..Read$GT$::parse_str::he1a4033666e02ff0` | 1 | 0.69% |
| `hashbrown::raw::RawTable$LT$T$C$A$GT$::reserve_rehash::h4abe27614ca80dbd` | 1 | 0.69% |

