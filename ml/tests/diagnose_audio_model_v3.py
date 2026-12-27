from transformers import AutoConfig, AutoFeatureExtractor

MODEL_NAME = "MelodyMachine/Deepfake-audio-detection-V2"

print("=" * 60)
print("VERIFACT AUDIO MODEL V3 — CONFIGURATION DIAGNOSTICS")
print("=" * 60)

print("\n1. Loading model configuration...")
config = AutoConfig.from_pretrained(MODEL_NAME)

print("\nArchitecture:")
print(config.architectures)

print("\nNumber of labels:")
print(config.num_labels)

print("\nLabel mapping:")
print(config.id2label)

print("\nModel type:")
print(config.model_type)

print("\n2. Loading feature extractor...")
extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)

print("\nFeature extractor class:")
print(type(extractor).__name__)

print("\nFeature extractor configuration:")
print(extractor)

print("\nExpected sample rate:")
print(getattr(extractor, "sampling_rate", "Not specified"))

print("\nNormalization enabled:")
print(getattr(extractor, "do_normalize", "Not specified"))

print("\nAttention mask setting:")
print(getattr(extractor, "return_attention_mask", "Not specified"))

print("\n3. Diagnostic complete.")