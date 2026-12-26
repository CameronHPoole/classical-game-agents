//! Pure-Rust Settlers of Catan engine with bitset board topology, Expectiminimax
//! Alpha-Beta search, Cameron's phase-aware CognitivePlayer evaluation, and ISMCTS.

pub mod agent;
pub mod eval;
pub mod observation;
pub mod search;
pub mod state;
pub mod topology;
