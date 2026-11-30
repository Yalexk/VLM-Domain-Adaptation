"""Stanford Dogs: 20,580 photos of 120 breeds (12,000 train / 8,580 test, the official split).

The hub copy's ClassLabel names are ImageNet WordNet folders, e.g. "n02085620-Chihuahua" or
"n02086910-papillon". The WordNet id and the underscores are stripped, so labels read
"Chihuahua", "papillon", "German short-haired pointer".
"""

import re
from functools import cached_property

from datasets import load_dataset_builder

from .base import DatasetSpec

# "n02085620-" prefix
WNID = re.compile(r"^n\d+-")


def breed_from_folder(name):
	"""'n02087394-Rhodesian_ridgeback' -> 'Rhodesian ridgeback'."""
	return WNID.sub("", name).replace("_", " ").strip()


class DogsSpec(DatasetSpec):
	@cached_property
	def folder_names(self):
		# The 120 raw ClassLabel names. Read from the hub metadata, so this downloads no images.
		return load_dataset_builder(self.hf_id).info.features[self.label_column].names

	@cached_property
	def class_names(self):
		# TODO(owner): some ImageNet names aren't what a person (or the LM) would say:
		#   "Blenheim spaniel" (Cavalier King Charles), "Pembroke" / "Cardigan" (Welsh corgis),
		#   "clumber", "dhole", "African hunting dog", "toy terrier", "Brabancon griffon".
		# Zero-shot will lose points on these even when the model is right. Decide whether to
		# rename them (a small dict here), or keep ImageNet's names and let fine-tuning teach them.
		# Also check that no two names collide once lowercased by eval's normalize().
		return sorted(breed_from_folder(n) for n in self.folder_names)


DOGS = DogsSpec(
	name="dogs",
	hf_id="maurice-fp/stanford-dogs",
	# TODO(owner): tune on ~20 train images like you did for birds (data/birds.py), then freeze it
	# before any fine-tuning run so zero-shot and fine-tuned use the same question.
	prompt="Identify the dog breed in this photo. Reply with its full breed name only, for example Golden Retriever.",
	label_column="label",
	to_label=lambda i, spec: breed_from_folder(spec.folder_names[i]),
)
