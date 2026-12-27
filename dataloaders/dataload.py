# encoding: utf-8


import json
from bisect import bisect_right
import torch
from tokenizers import BertWordPieceTokenizer,ByteLevelBPETokenizer
from tokenizers.processors import TemplateProcessing,BertProcessing
from torch.utils.data import Dataset
from allennlp.data.dataset_readers.dataset_utils import enumerate_spans



class BERTNERDataset(Dataset):
	"""
	Args:
		json_path: path to spanner style json
		tokenizer: BertTokenizer
		max_length: int, max length of query+context
		possible_only: if True, only use possible samples that contain answer for the query/context

	"""

	def __init__(self, args,json_path, tokenizer: BertWordPieceTokenizer, max_length: int = 128, possible_only=False,
				 pad_to_maxlen=False):
		self.all_data = json.load(open(json_path, encoding="utf-8"))
		self.tokenzier = tokenizer
		self.max_length = max_length
		self.possible_only = possible_only
		if self.possible_only:
			self.all_data = [
				x for x in self.all_data if x["start_position"]
			]
		self.pad_to_maxlen = pad_to_maxlen

		self.args = args

		self.max_spanLen = self.args.max_spanLen
		width = min(self.max_spanLen, self.max_length - 1)
		self.max_num_span = self.max_length * width - width * (width + 1) // 2
		self.dataname = self.args.dataname
		self.spancase2idx_dic = {}

	def __len__(self):
		return len(self.all_data)

	def __getitem__(self, item):
		"""
		Return token tensors, aligned span features, and word-level metadata.
		All real spans use inclusive endpoints and exclude special tokens.
		"""
		label2idx = {}
		label2idx_list = self.args.label2idx_list
		for labidx in label2idx_list:
			lab, idx = labidx
			label2idx[lab] = int(idx)
		# end{get the label2idx dictionary}

		# begin{get the morph2idx dictionary}
		morph2idx = {}
		morph2idx_list = self.args.morph2idx_list
		for morphidx in morph2idx_list:
			morph, idx = morphidx
			morph2idx[morph] = int(idx)
		# end{get the morph2idx dictionary}

		data = self.all_data[item]
		tokenizer = self.tokenzier

		# Use the same whitespace boundaries for tokenization and annotated words.
		words = data["context"].split()
		encoded = tokenizer.encode(" ".join(words), add_special_tokens=True)
		candidates = enumerate_spans(words, max_span_width=self.max_spanLen)
		all_span_idxs_ltoken, all_span_word, labels, all_span_idxs = self.convert2tokenIdx(
			words, encoded.ids, encoded.type_ids, encoded.offsets, candidates,
			data["span_posLabel"], return_word_spans=True)

		# Truncation can remove spans in the middle of the enumeration. Build
		# every field from the same retained word spans, never from a prefix.
		span_label_ltoken = [label2idx[label] for label in labels.values()]
		all_span_weights = [
			1.0 if "{};{}".format(i, j) in data["span_posLabel"] else self.args.neg_span_weight
			for i, j in all_span_idxs
		]
		all_span_lens = [j - i + 1 for i, j in all_span_idxs]
		morph_idxs = self.case_feature_tokenLevel(morph2idx, all_span_idxs, words, self.max_spanLen)
		real_span_mask_ltoken = [1] * len(all_span_idxs)

		tokens = encoded.ids[:self.max_length]
		type_ids = encoded.type_ids[:self.max_length]
		if len(encoded.ids) > self.max_length:
			tokens[-1] = tokenizer.token_to_id("[SEP]")

		if self.pad_to_maxlen:
			tokens = self.pad(tokens, 0)
			type_ids = self.pad(type_ids, 1)

		# The collator needs a span axis even when no whole word fits.
		if self.pad_to_maxlen or not all_span_idxs:
			size = self.max_num_span if self.pad_to_maxlen else 1
			self.pad(all_span_idxs_ltoken, (0, 0), size)
			self.pad(real_span_mask_ltoken, 0, size)
			self.pad(span_label_ltoken, 0, size)
			self.pad(all_span_lens, 0, size)
			self.pad(morph_idxs, [0] * self.max_spanLen, size)
			self.pad(all_span_weights, 0, size)

		tokens = torch.LongTensor(tokens)
		type_ids = torch.LongTensor(type_ids)  # use to split the first and second sentence.
		all_span_idxs_ltoken = torch.LongTensor(all_span_idxs_ltoken)
		real_span_mask_ltoken = torch.LongTensor(real_span_mask_ltoken)
		span_label_ltoken = torch.LongTensor(span_label_ltoken)
		all_span_lens = torch.LongTensor(all_span_lens)
		morph_idxs = torch.LongTensor(morph_idxs)
		all_span_weights = torch.Tensor(all_span_weights)



		return [
			tokens,
			type_ids,  # use to split the first and second sentence.
			all_span_idxs_ltoken,
			morph_idxs,
			span_label_ltoken,
			all_span_lens,
			all_span_weights,
			real_span_mask_ltoken,
			words,
			all_span_word,
			all_span_idxs,
		]


	def case_feature_tokenLevel(self, morph2idx, span_idxs, words, max_spanlen):
		'''
		this function use to characterize the capitalization feature.
		:return:
		'''
		caseidxs = []

		for idxs in span_idxs:
			sid, eid = idxs
			span_word = words[sid:eid + 1]
			caseidx1 = [0 for _ in range(max_spanlen)]
			for j,token in enumerate(span_word):
				tfeat = ''
				if token.isupper():
					tfeat = 'isupper'
				elif token.islower():
					tfeat = 'islower'
				elif token.istitle():
					tfeat = 'istitle'
				elif token.isdigit():
					tfeat = 'isdigit'
				else:
					tfeat = 'other'
				caseidx1[j] =morph2idx[tfeat]
			caseidxs.append(caseidx1)

		return caseidxs


	def case_feature_spanLevel(self,spancase2idx_dic,span_idxs,words):
		'''
		this function use to characterize the capitalization feature.
		:return:
		'''

		case2idx = {'isupper': 0, 'islower': 1, 'istitle': 2, 'isdigit': 3, 'other': 4}

		caseidx = []
		for idxs in span_idxs:
			sid, eid = idxs
			span_word = words[sid:eid+1]
			caseidx1 = []
			for token in span_word:
				tfeat = ''
				if token.isupper():
					tfeat='isupper'
				elif token.islower():
					tfeat = 'islower'
				elif token.istitle():
					tfeat = 'istitle'
				elif token.isdigit():
					tfeat = 'isdigit'
				else:
					tfeat = 'other'
				caseidx1.append(tfeat)

			caseidx1_str = ' '.join(caseidx1)
			if caseidx1_str not in spancase2idx_dic:
				spancase2idx_dic[caseidx1_str] = len(spancase2idx_dic)+1
			caseidx.append(spancase2idx_dic[caseidx1_str])

		return caseidx,spancase2idx_dic








	def pad(self, lst, value=None, max_length=None):
		max_length = max_length or self.max_length
		while len(lst) < max_length:
			lst.append(value)
		return lst

	def convert2tokenIdx(self, words, tokens, type_ids, offsets, span_idxs, span_idxLab,
						 return_word_spans=False):
		# Assign pieces to original words by overlap. A normalizer can drop
		# characters (e.g. a combining accent) at a word boundary.
		starts, ends = [], []
		start = 0
		for word in words:
			starts.append(start)
			ends.append(start + len(word))
			start = ends[-1] + 1

		first, last = {}, {}
		for pos, (left, right) in enumerate(offsets):
			if left == right:
				continue
			word = bisect_right(ends, left)
			if word < len(words) and right > starts[word]:
				first.setdefault(word, pos)
				last[word] = pos

		token_spans, span_words, labels, kept = [], [], {}, []
		for i, j in span_idxs:
			# The last token position is reserved for [SEP]. Skip spans
			# crossing a word the tokenizer discarded altogether.
			if j not in last or last[j] >= self.max_length - 1:
				continue
			if any(k not in first for k in range(i, j + 1)):
				continue
			kept.append((i, j))
			token_spans.append((first[i], last[j]))
			span_words.append(words[i:j + 1])
			key = "{};{}".format(starts[i], ends[j])
			labels[key] = span_idxLab.get("{};{}".format(i, j), "O")

		result = token_spans, span_words, labels
		return result + (kept,) if return_word_spans else result
