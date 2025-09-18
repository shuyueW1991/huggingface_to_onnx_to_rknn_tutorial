import numpy as np
from transformers import AutoTokenizer
from rknn.runtime.py import rknn_runtime

class LlamaRKNNPipeline:
    def __init__(self, model_path, tokenizer_name="meta-llama/Llama-3.2-1B-Instruct"):
        # Load tokenizer (you'll need transformers library)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize RKNN runtime
        self.rknn_lite = rknn_runtime.RKNNLite()
        ret = self.rknn_lite.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError('Load RKNN model failed')
        
        ret = self.rknn_lite.init_runtime()
        if ret != 0:
            raise RuntimeError('Init runtime environment failed')
        
        self.max_seq_len = 128  # Match the model's compiled sequence length

    def generate_text(self, prompt, max_new_tokens=20):
        """Generate text from a prompt"""
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="np", truncation=True, max_length=self.max_seq_len-max_new_tokens)
        input_ids = inputs['input_ids']
        
        original_length = input_ids.shape[1]
        generated_ids = input_ids.copy()
        
        for _ in range(max_new_tokens):
            # Prepare inputs for RKNN
            current_length = generated_ids.shape[1]
            if current_length >= self.max_seq_len:
                break
                
            # Pad to model's expected length
            padded_input_ids = np.zeros((1, self.max_seq_len), dtype=np.int64)
            padded_input_ids[0, :current_length] = generated_ids[0]
            
            # Create attention mask
            attention_mask = np.zeros((1, self.max_seq_len), dtype=np.int64)
            attention_mask[0, :current_length] = 1
            
            # Create position ids
            position_ids = np.arange(self.max_seq_len, dtype=np.int64).reshape(1, -1)
            
            # Run inference
            outputs = self.rknn_lite.inference(inputs=[
                padded_input_ids,
                attention_mask,
                position_ids
            ])
            
            if outputs is None:
                break
                
            # Get next token
            logits = outputs[0]
            next_token_logits = logits[0, current_length-1, :]
            next_token_id = np.argmax(next_token_logits)
            
            # Stop if EOS token
            if next_token_id == self.tokenizer.eos_token_id:
                break
                
            # Add to generated sequence
            generated_ids = np.concatenate([
                generated_ids, 
                np.array([[next_token_id]], dtype=np.int64)
            ], axis=1)
        
        # Decode only the newly generated tokens
        new_tokens = generated_ids[0, original_length:]
        generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        return generated_text

    def release(self):
        self.rknn_lite.release()

# Example usage
def main():
    pipeline = LlamaRKNNPipeline('llama3.2-1b-instruct.rknn')
    
    try:
        prompt = "The future of AI is"
        result = pipeline.generate_text(prompt, max_new_tokens=20)
        print(f"Prompt: {prompt}")
        print(f"Generated: {result}")
        
    finally:
        pipeline.release()

if __name__ == "__main__":
    main()