// Hy4.1 flash engine. The decode engine is built here; until it exists, the indexer verification used by `check` lives in test.rs.
#![allow(dead_code)]
pub fn verify_indexer() -> Result<String, String> { super::test::verify_indexer() }
