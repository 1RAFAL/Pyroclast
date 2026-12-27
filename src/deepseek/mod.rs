// DeepSeek V4.1 Flash, with experts of 1.6 to 3.1 bits.
pub mod args;
pub mod chat;
pub mod experts;
pub use experts as maths;
pub mod eyes;
pub mod model;
pub mod plain;
pub mod raw;
pub mod table;
pub mod test;
pub mod whole;
pub mod engine {
    include!("../engine.rs");
    include!("graph.rs");
}
