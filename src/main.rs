use llama_cpp::standard_sampler::StandardSampler;
use llama_cpp::{LlamaModel, LlamaParams, SessionParams};
use std::io::Write;

fn main() {
    // You can find the model at: https://huggingface.co/models?search=tinyllama-1.1b-chat-v1.0.Q8_0
    let model = LlamaModel::load_from_file(
        "../tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
        LlamaParams::default(),
    )
    .expect("Could not load model");

    let mut ctx = model
        .create_session(SessionParams::default())
        .expect("Failed to create session");

    let system_prompt = "You are a concise computer science assistant.";
    let user_query = "What is the rust programming language";
    
    let formatted_prompt = format!(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n\
         {}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n\
         {}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        system_prompt, user_query
    );

    ctx.advance_context(formatted_prompt).unwrap();

    let max_tokens = 1024;
    let mut decoded_tokens = 0;

    let completions = ctx
        .start_completing_with(StandardSampler::default(), 1024)
        .unwrap()
        .into_strings();

    for completion in completions {
        // The model will output an <|eot_id|> token (or string representation) when it is done.
        // The loop will break to prevent the model from rambling if it occurs.
        if completion.contains("<|eot_id|>") {
            break;
        }

        print!("{completion}");
        let _ = std::io::stdout().flush();

        decoded_tokens += 1;
        if decoded_tokens > max_tokens {
            break;
        }
    }
    println!(); // Clear the line at the end
}
