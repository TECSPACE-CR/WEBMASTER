"""Música del reel en Colab con ACE-Step 1.5 (pesos con licencia MIT): ocho candidatas instrumentales -> musica_0..7.wav; salta las que ya existen
  Necesita un entorno aparte (qwen-tts fija versiones viejas) y la GPU libre:
  python -m venv --system-site-packages --without-pip mus && pip --python mus/bin/python install -U diffusers transformers huggingface_hub accelerate
  mus/bin/python colab_musica.py"""
import os
import soundfile as sf
import torch
from diffusers import AceStepPipeline

p = AceStepPipeline.from_pretrained("ACE-Step/acestep-v15-xl-turbo-diffusers", torch_dtype=torch.bfloat16, device_map="cuda")  # directo a la GPU: la RAM de Colab no alcanza; con float16 sale nan
if hasattr(p.vae, "enable_tiling"):
    p.vae.enable_tiling()
ESTILOS = ["Instrumental cinematic electronic trailer for a space mission, tense pulsing synth bass intro, driving hybrid drums, bright plucked arpeggios, rising build-up, soaring uplifting finale, modern, polished, no vocals",
           "Instrumental upbeat future bass and indie electronic, curious and adventurous, warm analog synths, punchy drums, claps, sparkling bells, science video soundtrack, energetic drop, no vocals",
           "Instrumental synthwave with orchestral strings, countdown tension, ticking percussion, deep sub bass, heroic brass and pads at the end, space exploration documentary, no vocals",
           "Instrumental lo-fi hip hop, relaxed and curious, soft electric piano, vinyl warmth, mellow boom bap drums, round bass, gentle background music for a science explainer, no vocals",
           "Instrumental minimal ambient electronic, airy pads, soft plucks, sense of wonder, slow gentle pulse, sparse, calm background for narration, space documentary, no vocals",
           "Instrumental acoustic indie, bright ukulele and fingerpicked guitar, light percussion, warm and friendly, optimistic student project video, simple background music, no vocals",
           "Instrumental orchestral adventure, light pizzicato strings, marimba, playful then epic, french horns and soft timpani, discovery and flight, film score, no vocals",
           "Instrumental latin electronic fusion, soft marimba, congas and shakers, warm synth bass, fresh and modern, central american flavor, upbeat but light, no vocals"]
for i, e in enumerate(ESTILOS):
    if os.path.exists(f"musica_{i}.wav"):
        continue
    a = p(prompt=e, lyrics="[instrumental]", audio_duration=62.0, bpm=120, num_inference_steps=8, generator=torch.Generator("cpu").manual_seed(7 + i)).audios[0]
    assert torch.isfinite(a).all(), "salida con nan"
    sf.write(f"musica_{i}.wav", a.T.cpu().float().numpy(), p.sample_rate)
    print(i, a.shape, float(a.abs().max()), flush=True)
