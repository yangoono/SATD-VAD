import numpy as np
import torch

class EvidenceRetriever:
    """
    Layer 4: Hierarchical Probability Evidence Retrieval
    Convert text evidence into continuous probabilities.
    Supports Object (based on YOLO-World) and Action/Context (based on CLIP + Max Aggregation).
    """
    def __init__(self, detector, clip_model, clip_processor, device="cpu"):
        self.detector = detector
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.device = device
        
    def _sample_frames(self, frames, num_frames=8):
        """Uniformly sample up to num_frames keyframes from a clip."""
        if not frames:
            return []
        if num_frames is None or len(frames) <= num_frames:
            return list(frames)
        indices = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
        return [frames[i] for i in indices]

    def _get_object_prob(self, query, frames, num_frames=8):
        """
        Object-level evidence: detected using YOLO-World across sampled frames.
        Takes the maximum detection confidence across all scanned frames as P(e_obj).
        """
        if isinstance(frames, list):
            scan_frames = self._sample_frames(frames, num_frames=num_frames)
        elif frames is not None:
            scan_frames = [frames]
        else:
            scan_frames = []

        if not scan_frames:
            return 0.001

        self.detector.set_vocabulary([query])
        # Use extremely low confidence threshold to let the model output possibilities
        if hasattr(self.detector, 'detect_batch'):
            results_list = self.detector.detect_batch(scan_frames, conf=0.01)
        else:
            results_list = [self.detector.detect(f, conf=0.01) for f in scan_frames]

        max_conf = 0.001 # Base minimum probability to prevent log(0)
        for results in results_list:
            if results.boxes is not None and len(results.boxes) > 0:
                confs = results.boxes.conf.cpu().numpy()
                if len(confs) > 0:
                    max_conf = max(max_conf, float(np.max(confs)))

        # Restoring default vocabulary can be controlled externally
        return max_conf

    def _get_action_prob(self, query, event_clip_frames):
        """
        Action/Relation-level evidence: using CLIP Text-Image similarity.
        Applies Sigmoid calibration and Max Aggregation over frames to retain peak sensitivity
        to transient anomalies (paper Section 3.4 & Fig. 2).
        """
        from PIL import Image
        import cv2
        
        if not event_clip_frames:
            return 0.001
            
        # Convert opencv format to PIL
        pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in event_clip_frames]
        
        inputs = self.clip_processor(text=[query], images=pil_frames, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            logits_per_image = outputs.logits_per_image # Image-text similarity score
            probs = logits_per_image.softmax(dim=1) # Not strictly category probability, just for normalization reference
            
            # Use simple cosine similarity and normalize to [0, 1] as approximate probability
            image_embeds = outputs.image_embeds
            text_embeds = outputs.text_embeds
            
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
            
            # shape: (num_frames, 1)
            similarities = (image_embeds @ text_embeds.T).squeeze()
            
            if len(similarities.shape) == 0:
                similarities = similarities.unsqueeze(0)
                
            sim_np = similarities.cpu().numpy()
            
        # [Core Fix: Resolve probability calibration imbalance between CLIP and YOLO]
        # CLIP's text-image cosine similarity is usually pure background noise (completely irrelevant) between 0.2~0.25
        # Only above 0.28~0.30 does it represent the true existence of the relevant action.
        # The previous (sim+1)/2 would map 0.25 noise to a high probability of 0.625, causing abnormal actions to be frequently misjudged as existing!
        # We use a Sigmoid function to map 0.25 close to 0, and 0.30 close to 1.
        bias = 0.26  # Set 0.26 as the true/false boundary (can be fine-tuned based on actual model)
        scale = 40.0 # Steepness
        
        # Sigmoid mapping
        mapped_probs = 1.0 / (1.0 + np.exp(-scale * (sim_np - bias)))
        
        # Limit to [0.001, 0.99]
        mapped_probs = np.clip(mapped_probs, 0.001, 0.99)
        
        # Max Aggregation over frames to retain peak sensitivity to transient, split-second anomalies
        p_act = float(np.max(mapped_probs))
        return p_act

    def retrieve(self, evidence_list, event_clip, num_frames=8):
        """
        Process the list of evidence returned by the VLM.
        Object queries are aggregated by taking the maximum detection confidence across sampled clip frames.
        Returns a dictionary of evidence probabilities.
        """
        print(f"[Layer 4 - EvidenceRetriever] Starting probabilistic evidence retrieval...")
        probs_dict = {}
        key_frame = event_clip.get('key_frame')
        clip_frames = event_clip.get('clip_frames') or ([key_frame] if key_frame is not None else [])
        
        object_queries = []
        seen_object_queries = set()
        for ev in evidence_list:
            q = ev.get('query', '')
            if ev.get('type', 'object') == 'object' and q and q not in seen_object_queries:
                seen_object_queries.add(q)
                object_queries.append(q)
                
        if object_queries:
            for q in object_queries:
                probs_dict[q] = 0.001

            scan_frames = self._sample_frames(clip_frames, num_frames=num_frames)
            if scan_frames:
                self.detector.set_vocabulary(object_queries)
                if hasattr(self.detector, 'detect_batch'):
                    results_list = self.detector.detect_batch(scan_frames, conf=0.01)
                else:
                    results_list = [self.detector.detect(f, conf=0.01) for f in scan_frames]

                # Multi-frame Max Aggregation across all scanned frames
                for results in results_list:
                    if results.boxes is not None and len(results.boxes) > 0:
                        confs = results.boxes.conf.cpu().numpy()
                        clss = results.boxes.cls.cpu().numpy().astype(int)
                        
                        for c_id, conf in zip(clss, confs):
                            if c_id < len(object_queries):
                                q = object_queries[c_id]
                                if conf > probs_dict[q]:
                                    probs_dict[q] = float(conf)
        
        for ev in evidence_list:
            query = ev.get('query', '')
            ev_type = ev.get('type', 'object')
            
            if not query:
                continue
                
            if ev_type == 'object':
                p = probs_dict.get(query, 0.001)
            else:
                p = self._get_action_prob(query, clip_frames)
                probs_dict[query] = p
                
            print(f"  - Evidence [{query}] ({ev_type}): P = {p:.4f}")
            
        return probs_dict
