"""Evaluate many questions against the same image using BLIP's cross-attention cache."""

from utils.data_loader import decode_image


class GroupedBlipScorer:
    def __init__(self, reranker, texts):
        from transformers.cache_utils import DynamicCache, EncoderDecoderCache

        self.dynamic_cache = DynamicCache
        self.encoder_decoder_cache = EncoderDecoderCache
        self.reranker = reranker
        self.tokens = reranker.processor.tokenizer(
            texts, truncation=True, max_length=50, padding=True, return_tensors="pt",
        ).to(reranker.device)
        self.lengths = self.tokens.attention_mask.sum(dim=1).cpu().tolist()

    def _vision(self, raw):
        reranker = self.reranker
        pixels = reranker.processor.image_processor([decode_image(raw)], return_tensors="pt").pixel_values
        return reranker.model.vision_model(pixel_values=pixels.to(reranker.device, dtype=reranker.dtype)).last_hidden_state

    def _cross_cache(self, image):
        states = []
        for layer in self.reranker.model.text_encoder.encoder.layer:
            attention = layer.crossattention.self
            heads, dimension = attention.num_attention_heads, attention.attention_head_size
            key = attention.key(image).view(1, -1, heads, dimension).transpose(1, 2)
            value = attention.value(image).view(1, -1, heads, dimension).transpose(1, 2)
            states.append((key, value))
        return self.dynamic_cache(states)

    def score_image(self, raw, indices, batch_size):
        """Emit scores in input order while packing masked text batches by length."""
        if not indices or batch_size < 1:
            raise ValueError("Expected nonempty text indices and positive batch size")
        reranker = self.reranker
        torch = reranker.torch
        ordered = sorted(indices, key=self.lengths.__getitem__)
        scores = {}
        with torch.inference_mode():
            image = self._vision(raw)
            cross_cache = self._cross_cache(image)
            for offset in range(0, len(ordered), batch_size):
                batch = ordered[offset:offset + batch_size]
                length = self.lengths[batch[-1]]
                cache = self.encoder_decoder_cache(self.dynamic_cache(), cross_cache)
                output = reranker.model.text_encoder(
                    input_ids=self.tokens.input_ids[batch, :length],
                    attention_mask=self.tokens.attention_mask[batch, :length],
                    encoder_hidden_states=image.expand(len(batch), -1, -1),
                    past_key_values=cache,
                )
                logits = reranker.model.itm_head(output.last_hidden_state[:, 0, :])
                batch_scores = logits.float().softmax(dim=-1)[:, 1].cpu().tolist()
                scores.update(zip(batch, batch_scores, strict=True))
        return [scores[index] for index in indices]

    def parity(self, images, texts, mixed_queries, raw_by_id, batch_size):
        """Compare identical pairs with the online BLIP forward on this device."""
        errors = []
        top1_matches = 0
        by_image = {image: self.score_image(raw_by_id[image], mixed_queries, batch_size) for image in images}
        for position, query in enumerate(mixed_queries):
            observed = [by_image[image][position] for image in images]
            reference, _, _ = self.reranker.score(texts[query], [raw_by_id[image] for image in images], batch_size)
            top1_matches += max(range(len(observed)), key=observed.__getitem__) == max(range(len(reference)), key=reference.__getitem__)
            errors.extend(abs(a - b) for a, b in zip(reference, observed, strict=True))
        return {"compared_pairs": len(errors), "mean_absolute_error": sum(errors) / len(errors),
                "max_absolute_error": max(errors), "top1_matches": top1_matches, "queries": len(mixed_queries)}
