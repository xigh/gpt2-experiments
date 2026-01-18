# BASE

% cargo run --release -- --model rust-models/gpt2 --prompt "Once upon a time" --max-tokens 50 --profile
   Compiling gpt2-rs v0.1.0 (/Users/zexigh/zsrc/gpt2-rs)
    Finished `release` profile [optimized + debuginfo] target(s) in 2.59s
     Running `target/release/gpt2-rs --model rust-models/gpt2 --prompt 'Once upon a time' --max-tokens 50 --profile`
Prompt: Once upon a time, the world was a place of great beauty and great danger.PROFILE token 1: 564.365 ms
PROFILE token 2: 638.849 ms
PROFILE token 3: 758.925 ms
PROFILE token 4: 879.203 ms
PROFILE token 5: 1007.539 ms
PROFILE token 6: 1127.396 ms
PROFILE token 7: 1232.635 ms
PROFILE token 8: 1354.129 ms
PROFILE token 9: 1499.646 ms
PROFILE token 10: 1600.529 ms
PROFILE token 11: 1721.911 ms
PROFILE token 12: 1914.012 ms
PROFILE token 13: 1936.284 ms
PROFILE total_tokens=13 total_ms=16235.423 avg_ms=1248.879

--- 

% cargo run --release -- --model rust-models/gpt2 --prompt "Once upon a time" --max-tokens 50 --profile
    Finished `release` profile [optimized + debuginfo] target(s) in 0.13s
     Running `target/release/gpt2-rs --model rust-models/gpt2 --prompt 'Once upon a time' --max-tokens 50 --profile`
Prompt: Once upon a time, the world was a place of great beauty and great danger.PROFILE token 1: 112.391 ms
PROFILE token 2: 104.086 ms
PROFILE token 3: 123.212 ms
PROFILE token 4: 141.712 ms
PROFILE token 5: 161.374 ms
PROFILE token 6: 180.259 ms
PROFILE token 7: 198.978 ms
PROFILE token 8: 218.256 ms
PROFILE token 9: 238.090 ms
PROFILE token 10: 256.546 ms
PROFILE token 11: 275.372 ms
PROFILE token 12: 294.563 ms
PROFILE token 13: 313.480 ms
PROFILE total_tokens=13 total_ms=2618.320 avg_ms=201.409
POOL hits=1743 misses=26 returns=2444 pool_len=701 pool_bytes=47355032
