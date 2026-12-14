//! Models V2 - Clean implementations using solid abstractions
//!
//! This module contains model implementations that use our new solid abstractions:
//! - TensorCore for unified tensor operations
//! - ModelCore for clean model interfaces
//! - WeightLoaderCore for format-agnostic weight loading
//!
//! All models in this module implement the Model trait and use consistent patterns.

// Core model families (completed migration) - WORKING MODELS
pub mod deepseek;
pub mod gemma;
pub mod llama;
pub mod mistral;
pub mod mixtral;
pub mod phi;
pub mod qwen;

// GPT family models
pub mod bloom;
pub mod gpt2;
pub mod gptj;
pub mod gptneox;
pub mod mpt;
pub mod opt;

// Code models
pub mod codellama;
pub mod starcoder;

// Standard decoder models
pub mod granite;
pub mod olmo;

// Additional model families
pub mod baichuan;
pub mod bert;
pub mod chatglm;
pub mod falcon;
pub mod internlm;
pub mod yi;

// Specialized architectures
pub mod clip;
pub mod llava;
pub mod mamba;
pub mod minicpm;
pub mod t5;
pub mod whisper;

// MoE (Mixture of Experts) models
pub mod arctic;
pub mod dbrx;
pub mod deepseek_moe;
pub mod grok;
pub mod jamba;

// RWKV / Linear Attention family
pub mod recurrent_gemma;
pub mod rwkv4;
pub mod rwkv6;

// Vision-Language models
pub mod cogvlm;
pub mod florence;
pub mod idefics;
pub mod internvl;
pub mod phi3_vision;
pub mod qwen2_vl;

// Audio/Speech models
pub mod encodec;
pub mod hubert;
pub mod musicgen;
pub mod wav2vec2;

pub mod traits {
    //! Common traits and utilities for V2 model implementations

    pub use crate::model_core::*;
    pub use crate::tensor_core::*;
    pub use crate::weight_loader_core::*;
}
