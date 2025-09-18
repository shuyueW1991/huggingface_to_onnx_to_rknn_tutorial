import numpy as np
from rknn.runtime.py import rknn_runtime

class LlamaRKNNInference:
    def __init__(self, model_path):
        # Initialize RKNN runtime
        self.rknn_lite = rknn_runtime.RKNNLite()
        
        # Load RKNN model
        print('--> Load RKNN model')
        ret = self.rknn_lite.load_rknn(model_path)
        if ret != 0:
            print('Load RKNN model failed')
            exit(ret)
        print('done')

        # Initialize runtime environment
        print('--> Init runtime environment')
        ret = self.rknn_lite.init_runtime()
        if ret != 0:
            print('Init runtime environment failed!')
            exit(ret)
        print('done')

    def generate(self, input_ids, attention_mask=None, position_ids=None, max_length=50):
        """
        Generate text using the RKNN model
        """
        # Convert inputs to correct format and shape [1, sequence_length]
        if len(input_ids.shape) == 1:
            input_ids = input_ids.reshape(1, -1)
        
        # Ensure inputs fit the model's expected shape (1, 128 in our case)
        seq_len = input_ids.shape[1]
        if seq_len > 128:
            input_ids = input_ids[:, :128]  # Truncate if too long
            seq_len = 128
        elif seq_len < 128:
            # Pad with zeros if too short (you might want to use a proper pad token)
            padding = np.zeros((1, 128 - seq_len), dtype=input_ids.dtype)
            input_ids = np.concatenate([input_ids, padding], axis=1)
        
        # Create attention_mask and position_ids if not provided
        if attention_mask is None:
            attention_mask = np.ones_like(input_ids)
            attention_mask[:, seq_len:] = 0  # Mask padded tokens
            
        if position_ids is None:
            position_ids = np.arange(128).reshape(1, -1)

        # Prepare inputs
        inputs = [
            input_ids.astype(np.int64),
            attention_mask.astype(np.int64), 
            position_ids.astype(np.int64)
        ]

        # Run inference
        outputs = self.rknn_lite.inference(inputs=inputs)
        
        if outputs is None:
            print('Inference failed!')
            return None
            
        # outputs[0] should be logits with shape [1, 128, 128256]
        logits = outputs[0]
        
        # Get the last token's logits and find the most probable next token
        last_token_logits = logits[0, seq_len-1, :]  # Shape: [128256]
        next_token_id = np.argmax(last_token_logits)
        
        return next_token_id, logits

    def release(self):
        self.rknn_lite.release()

# Example usage
def main():
    # Initialize model
    model = LlamaRKNNInference('llama3.2-1b-instruct.rknn')
    
    # Example input (you'll need to tokenize your text first)
    # This is just dummy data - replace with actual tokenized input
    sample_input_ids = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)  # [1, 5]
    
    try:
        # Run inference
        next_token, logits = model.generate(sample_input_ids)
        print(f"Next token ID: {next_token}")
        print(f"Logits shape: {logits.shape}")
        
    finally:
        # Always release resources
        model.release()

if __name__ == "__main__":
    main()