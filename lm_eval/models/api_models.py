import abc
import asyncio
import copy
import itertools
import json
import logging
import ssl
from pathlib import Path
from functools import cached_property
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)


try:
    import requests
    from aiohttp import ClientSession, ClientTimeout, TCPConnector
    from tenacity import RetryError, retry, stop_after_attempt, wait_exponential
    from tqdm import tqdm
    from tqdm.asyncio import tqdm_asyncio
except ModuleNotFoundError:
    pass


from importlib.util import find_spec

from lm_eval import utils
from lm_eval.api.instance import Instance
from lm_eval.api.model import TemplateLM
from lm_eval.models.utils import Collator, chunks, configure_pad_token


eval_logger = logging.getLogger(__name__)

LogLikelihoodInputs = Union[
    Tuple[Tuple[str, str], List[int], List[int]],
    Tuple[
        Tuple[str, str],
        List[int],
        List[int],
        Optional[Tuple[Optional[str], Optional[int]]],
    ],
]


# utility class to keep track of json encoded chats
class JsonChatStr(NamedTuple):
    prompt: str

    def encode(self, encoding):
        return self.prompt.encode(encoding)


class TemplateAPI(TemplateLM):
    def __init__(
        self,
        model: str = None,
        pretrained: str = None,  # `model` takes precedence over `pretrained` when passed.
        base_url: str = None,
        tokenizer: Optional[str] = None,
        # Loglikelihood tasks require a tokenizer to calculate context lengths,
        # however the requests can be sent as a string if the API doesn't support token inputs.
        # use tokenized_requests=False
        tokenizer_backend: Optional[
            Literal["tiktoken", "huggingface", "None", "none"]
        ] = "huggingface",
        truncate: bool = False,
        # number of concurrent requests. More useful if not batching
        num_concurrent: int = 1,
        max_retries: int = 3,
        max_gen_toks: int = 256,
        batch_size: Union[str, int] = 1,
        seed: int = 1234,
        max_length: Optional[int] = 2048,
        add_bos_token: bool = False,
        custom_prefix_token_id: int = None,
        # send the requests as tokens or strings
        tokenized_requests: bool = True,
        trust_remote_code: bool = False,
        revision: Optional[str] = "main",
        use_fast_tokenizer: bool = True,
        verify_certificate: Union[bool, str, Path] = True,
        eos_string: str = None,
        # timeout in seconds
        timeout: int = 300,
        loglikelihood_context_overflow: Optional[
            Literal["error", "truncate", "middle"]
        ] = None,
        longbench_truncation_stats: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        missing_packages = [
            pkg
            for pkg in ["aiohttp", "tqdm", "tenacity", "requests"]
            if find_spec(pkg) is None
        ]
        if missing_packages:
            raise ModuleNotFoundError(
                f"Attempted to use an API model, but the required packages {missing_packages} are not installed. "
                'Please install these via `pip install lm-eval[api]` or `pip install -e ."[api]"`'
            )
        self.model = model or pretrained
        self.base_url = base_url
        self.tokenizer = tokenizer
        if not isinstance(batch_size, int) and "auto" in batch_size:
            eval_logger.warning(
                "Automatic batch size is not supported for API models. Defaulting to batch size 1."
            )
        elif int(batch_size) > 1:
            eval_logger.warning(
                "Batch size > 1 detected. Ensure your API supports batched requests with varying total sequence lengths."
            )
        self._batch_size = int(batch_size) if batch_size != "auto" else 1
        self._truncate = truncate
        self._max_gen_toks = int(max_gen_toks)
        self._seed = int(seed)
        # max_length - 1 as we always have 1 token for generation
        eval_logger.info(f"Using max length {max_length} - 1")
        self.max_length = max_length - 1
        self.loglikelihood_context_overflow_explicit = (
            loglikelihood_context_overflow is not None
        )
        if loglikelihood_context_overflow is None:
            loglikelihood_context_overflow = "truncate"
        if loglikelihood_context_overflow not in ("error", "truncate", "middle"):
            raise ValueError(
                "loglikelihood_context_overflow must be 'error', 'truncate', "
                "or 'middle'"
            )
        self.loglikelihood_context_overflow = loglikelihood_context_overflow
        self.longbench_truncation_stats = longbench_truncation_stats
        if int(num_concurrent) <= 1:
            eval_logger.info(
                "Concurrent requests are disabled. To enable concurrent requests, set `num_concurrent` > 1."
            )
        self._concurrent = int(num_concurrent)
        self.tokenizer_backend = (
            None if tokenizer_backend in ("None", "none") else tokenizer_backend
        )
        self.add_bos_token = add_bos_token
        self.custom_prefix_token_id = custom_prefix_token_id
        self.tokenized_requests = tokenized_requests
        self.max_retries = int(max_retries)
        self.verify_certificate = verify_certificate
        self._ssl_context = None
        if isinstance(verify_certificate, (str, Path)):
            raw_path = Path(verify_certificate)
            if raw_path.is_symlink():
                raise ValueError(
                    f"verify_certificate path must not be a symlink: {raw_path}"
                )
            try:
                resolved_path = raw_path.resolve(strict=True)
            except FileNotFoundError as exc:
                raise ValueError(
                    f"verify_certificate path does not exist: {raw_path}"
                ) from exc
            if not resolved_path.is_file():
                raise ValueError(
                    f"verify_certificate path must be a regular file: {resolved_path}"
                )
            ca_path = str(resolved_path)
            self.verify_certificate = ca_path
            self._ssl_context = ssl.create_default_context(cafile=ca_path)
        elif not isinstance(verify_certificate, bool):
            raise TypeError(
                "verify_certificate must be a bool or a path to a CA bundle"
            )
        self._eos_string = eos_string
        self.timeout = int(timeout)

        eval_logger.info(f"Using tokenizer {self.tokenizer_backend}")
        if self.tokenizer_backend is None:
            self.tokenizer = None
            self.tokenized_requests = False
        else:
            if self.tokenizer is None:
                if self.tokenizer_backend == "huggingface":
                    import transformers

                    self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                        self.tokenizer if self.tokenizer else self.model,
                        trust_remote_code=trust_remote_code,
                        revision=revision,
                        use_fast=use_fast_tokenizer,
                    )

                    # Not used as the API will handle padding but to mirror the behavior of the HFLM
                    self.tokenizer = configure_pad_token(self.tokenizer)
                elif self.tokenizer_backend == "tiktoken":
                    try:
                        import tiktoken

                        self.tokenizer = tiktoken.encoding_for_model(self.model)
                    except ModuleNotFoundError as e:
                        raise ModuleNotFoundError(
                            "Attempted to use 'openai' LM type, but the package `tiktoken` is not installed. "
                            "Please install it via `pip install lm-eval[api]` or `pip install -e .[api]`."
                        ) from e
                    if "openai" not in self.base_url:
                        eval_logger.warning(
                            f"Passed `base_url={self.base_url}` but using (OpenAI) Tiktoken tokenizer backend. "
                            "Pass `tokenizer_backend=huggingface` and provide the HF tokenizer name if your model does not use Tiktoken."
                        )
            else:
                import transformers

                assert isinstance(tokenizer, str), "tokenizer must be a string"
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    tokenizer,
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    use_fast=use_fast_tokenizer,
                )

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        """Encode likelihood requests while retaining task/document identity.

        The identity is used only for protocol accounting, so multiple-choice
        requests for the same LongBench document count as one truncated example.
        """
        new_reqs = []
        for request in requests:
            context, continuation = request.args
            if context == "":
                context_enc, continuation_enc = (
                    [self.prefix_token_id],
                    self.tok_encode(continuation),
                )
            else:
                context_enc, continuation_enc = self._encode_pair(
                    context, continuation
                )

            task_name = getattr(request, "task_name", None)
            doc_id = getattr(request, "doc_id", None)
            sample_id = (
                (task_name, doc_id)
                if task_name is not None and doc_id is not None
                else None
            )
            new_reqs.append(
                ((context, continuation), context_enc, continuation_enc, sample_id)
            )

        return self._loglikelihood_tokens(new_reqs, disable_tqdm=disable_tqdm)

    @abc.abstractmethod
    def _create_payload(
        self,
        messages: Union[List[List[int]], List[dict], List[str], str],
        *,
        generate: bool = True,
        gen_kwargs: Optional[dict] = None,
        seed: int = 1234,
        eos: str = None,
        **kwargs,
    ) -> dict:
        """This method is responsible for creating the json payload that will be sent to the API."""
        raise NotImplementedError

    def create_message(
        self,
        messages: Union[List[List[int]], List[str], List[JsonChatStr]],
        generate=False,
    ) -> Union[List[List[int]], List[dict], List[str], str]:
        """Helper method to transform the prompt into the expected API input format. messages consist of batched requests"""
        if isinstance(messages[0], JsonChatStr):
            # for chat completions we need to decode the json string to list[dict,...]
            assert self._batch_size == 1, (
                "non-tokenized chat requests are only supported with batch_size=1"
            )
            # list[dict["role":..., "content":...],...]
            return json.loads(messages[0].prompt)

        if not self.tokenized_requests:
            # if messages are tokenized:
            if isinstance(messages[0][0], int):
                # assuming decoding is lossless. However, this is only for loglikelihood requests
                # as we need to compute the context length. For generations, we don't need to tokenize.
                messages = self.decode_batch(messages)
            if self._batch_size <= 1:
                # if batch is 1 return str
                return messages[0]
            else:
                # list[str,...]
                return messages

        # list[list[int], ...]
        return messages

    @staticmethod
    @abc.abstractmethod
    def parse_logprobs(
        outputs: Union[Any, List[Any]],
        tokens: List[List[int]] = None,
        ctxlen: List[int] = None,
        **kwargs,
    ) -> List[Tuple[float, bool]]:
        """Method used to parse the logprobs from the (batched) API response. This method should return a list of tuples"""
        raise NotImplementedError

    @staticmethod
    @abc.abstractmethod
    def parse_generations(outputs: Union[Any, List[Any]], **kwargs) -> List[str]:
        """Method used to parse the generations from the (batched) API response. This method should return a list of str"""
        raise NotImplementedError

    @cached_property
    def api_key(self) -> str:
        """Override this property to return the API key for the API request."""
        return ""

    @cached_property
    def header(self) -> dict:
        """Override this property to return the headers for the API request."""
        return {"Authorization": f"Bearer {self.api_key}"}

    @property
    def tokenizer_name(self) -> str:
        """Must be defined for LM subclasses which implement Chat Templating.
        Should return the name of the tokenizer or chat template used.
        Used only to properly fingerprint caches when requests are being cached with `--cache_requests`, otherwise not used.
        """
        return ""

    def _render_hf_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool
    ) -> str:
        """Render a Hugging Face chat template with shared generation settings."""
        return self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=not add_generation_prompt,
        )

    def apply_chat_template(
        self, chat_history: List[Dict[str, str]], add_generation_prompt: bool = True
    ) -> Union[str, JsonChatStr]:
        """Applies a chat template to a list of chat history between user and model."""
        if self.tokenizer_backend == "huggingface" and self.tokenized_requests:
            return self._render_hf_chat_template(chat_history, add_generation_prompt)
        else:
            # bit of a hack. We'll load back before sending to the API
            return JsonChatStr(json.dumps(chat_history, ensure_ascii=False))

    @cached_property
    def eot_token_id(self) -> Optional[int]:
        if self.tokenizer is None:
            return None
        else:
            if self.tokenizer_backend == "huggingface":
                return self.tokenizer.eos_token_id
            elif self.tokenizer_backend == "tiktoken":
                return self.tokenizer.eot_token

    @cached_property
    def eos_string(self) -> Optional[str]:
        if self._eos_string:
            return self._eos_string
        elif self.tokenizer is not None:
            if self.tokenizer_backend == "huggingface":
                return self.tokenizer.eos_token
            elif self.tokenizer_backend == "tiktoken":
                return self.tokenizer.decode([self.tokenizer.eot_token])
        else:
            eval_logger.warning(
                "Cannot determine EOS string to pass to stop sequence. Manually set by passing `eos_string` to model_args."
            )
            return None

    @cached_property
    def prefix_token_id(self) -> Optional[int]:
        if self.tokenizer is None:
            return None
        else:
            if self.custom_prefix_token_id is not None:
                return self.custom_prefix_token_id
            if self.tokenizer_backend == "huggingface":
                if self.tokenizer.bos_token_id is not None:
                    return self.tokenizer.bos_token_id
                return self.tokenizer.eos_token_id
            else:
                return self.tokenizer.eot_token

    def tok_encode(
        self,
        string: str,
        left_truncate_len: int = None,
        add_special_tokens: bool = False,
        truncation: bool = False,
        **kwargs,
    ) -> Union[List[List[int]], List[int], List[str]]:
        if self.tokenizer_backend is None:
            return [string]
        elif self.tokenizer_backend == "huggingface":
            # by default for CausalLM - false or self.add_bos_token is set
            if not add_special_tokens:
                add_special_tokens = False or self.add_bos_token
            encoding: Union[List[List[int]], List[int]] = self.tokenizer(
                string,
                add_special_tokens=add_special_tokens,
                truncation=truncation,
                return_attention_mask=False,
            ).input_ids

            # left-truncate the encoded context to be at most `left_truncate_len` tokens long
            if left_truncate_len:
                if not isinstance(string, str):
                    encoding = [enc[-left_truncate_len:] for enc in encoding]
                else:
                    encoding = encoding[-left_truncate_len:]

            return encoding

        else:
            try:
                encoding = self.tokenizer.encode(string)
            except Exception:
                encoding = self.tokenizer.encode_batch(string)
            return encoding

    def decode_batch(self, tokens: List[List[int]]) -> List[str]:
        if self.tokenizer_backend == "huggingface":
            return self.tokenizer.batch_decode(tokens)
        elif self.tokenizer_backend == "tiktoken":
            return self.tokenizer.decode_batch(tokens)

    def model_call(
        self,
        messages: Union[List[List[int]], List[str], List[JsonChatStr]],
        *,
        generate: bool = True,
        gen_kwargs: Optional[Dict] = None,
        **kwargs,
    ) -> Optional[dict]:
        # !!! Copy: shared dict for each request, need new object !!!
        gen_kwargs = copy.deepcopy(gen_kwargs)
        try:
            response = requests.post(
                self.base_url,
                json=self._create_payload(
                    self.create_message(messages),
                    generate=generate,
                    gen_kwargs=gen_kwargs,
                    seed=self._seed,
                    eos=self.eos_string,
                    **kwargs,
                ),
                headers=self.header,
                verify=self.verify_certificate,
            )
            if not response.ok:
                eval_logger.warning(
                    f"API request failed with error message: {response.text}. Retrying..."
                )
            response.raise_for_status()
            return response.json()
        except RetryError:
            eval_logger.error(
                "API request failed after multiple retries. Please check the API status."
            )
            return None

    async def amodel_call(
        self,
        session: ClientSession,
        messages: Union[List[List[int]], List[str], List[JsonChatStr]],
        *,
        generate: bool = True,
        cache_keys: list = None,
        ctxlens: Optional[List[int]] = None,
        gen_kwargs: Optional[Dict] = None,
        **kwargs,
    ) -> Union[List[str], List[Tuple[float, bool]], None]:
        # !!! Copy: shared dict for each request, need new object !!!
        gen_kwargs = copy.deepcopy(gen_kwargs)
        payload = self._create_payload(
            self.create_message(messages),
            generate=generate,
            gen_kwargs=gen_kwargs,
            seed=self._seed,
            **kwargs,
        )
        cache_method = "generate_until" if generate else "loglikelihood"
        try:
            async with session.post(
                self.base_url,
                json=payload,
                headers=self.header,
            ) as response:
                if not response.ok:
                    error_text = await response.text()
                    eval_logger.warning(
                        f"API request failed with error message: {error_text}. Retrying..."
                    )
                # raising exception will retry the request
                response.raise_for_status()
                outputs = await response.json()
            answers = (
                self.parse_generations(
                    outputs=outputs,
                )
                if generate
                else self.parse_logprobs(
                    outputs=outputs,
                    tokens=messages,
                    ctxlens=ctxlens,
                )
            )
            if cache_keys:
                for res, cache in zip(answers, cache_keys):
                    self.cache_hook.add_partial(cache_method, cache, res)
            return answers
        # If the retries also fail
        except RetryError:
            eval_logger.error(
                "API request failed after multiple retries. Please check the API status."
            )
            return None

    def _middle_truncate_string_request(
        self, sent_text: str, continuation: str
    ) -> Tuple[List[int], str]:
        """Middle-truncate a decoded request while retaining its full choice."""
        if continuation and not sent_text.endswith(continuation):
            raise ValueError(
                "Cannot safely separate the answer-choice continuation from the "
                "decoded likelihood input; no request was sent."
            )

        prompt_text = sent_text[: -len(continuation)] if continuation else sent_text
        # Match normal loglikelihood encoding: encode the full pair and split it
        # at the prompt boundary. Encoding the continuation alone can add a BOS
        # token that would then appear between the prompt and answer choice.
        prompt_tokens, continuation_tokens = self._encode_pair(
            prompt_text, continuation
        )
        prompt_budget = self.max_length - len(continuation_tokens)
        if prompt_budget < 2:
            raise ValueError(
                "Answer-choice continuation leaves fewer than two prompt tokens, "
                "so middle truncation cannot preserve both prompt edges."
            )
        prompt_budget = min(prompt_budget, len(prompt_tokens))

        while prompt_budget >= 2:
            if prompt_budget == len(prompt_tokens):
                retained_prompt = prompt_tokens
            else:
                head_length = (prompt_budget + 1) // 2
                tail_length = prompt_budget // 2
                retained_prompt = prompt_tokens[:head_length]
                if tail_length:
                    retained_prompt += prompt_tokens[-tail_length:]

            candidate_tokens = retained_prompt + continuation_tokens
            candidate_text = self.decode_batch([candidate_tokens])[0]
            if continuation and not candidate_text.endswith(continuation):
                raise ValueError(
                    "Middle truncation did not preserve the full answer-choice "
                    "continuation; no request was sent."
                )

            sent_tokens = self.tok_encode(candidate_text)
            decoded_text = self.decode_batch([sent_tokens])[0]
            final_length = len(self.tok_encode(decoded_text))
            if (
                final_length <= self.max_length
                and (not continuation or decoded_text.endswith(continuation))
            ):
                return sent_tokens, decoded_text

            prompt_budget -= max(1, final_length - self.max_length)

        raise ValueError(
            "The answer-choice continuation and two prompt edge tokens do not fit "
            "within the input budget; no request was sent."
        )

    def batch_loglikelihood_requests(
        self, chunks: Iterable[List[LogLikelihoodInputs]]
    ) -> Tuple[List[List[int]], List[int], List[Tuple[str, str]]]:
        inputs = []
        ctxlens = []
        cache_keys = []
        for chunk in chunks:
            for request in chunk:
                cache_key, context_enc, continuation_enc = request[:3]
                sample_id = request[3] if len(request) > 3 else None
                total_length = len(context_enc) + len(continuation_enc)
                was_truncated = total_length > self.max_length
                if (
                    was_truncated
                    and self.loglikelihood_context_overflow == "error"
                ):
                    raise ValueError(
                        f"Loglikelihood input has {total_length} tokens, exceeding "
                        f"the {self.max_length}-token input budget (max_length minus "
                        "one output token). No truncated request was sent. Use a "
                        "larger supported context limit or select an explicit "
                        "loglikelihood_context_overflow policy."
                    )
                if (
                    was_truncated
                    and self.loglikelihood_context_overflow == "middle"
                ):
                    prompt_budget = self.max_length - len(continuation_enc)
                    if prompt_budget < 2:
                        raise ValueError(
                            "Answer-choice continuation leaves fewer than two "
                            "prompt tokens, so middle truncation cannot preserve "
                            "both prompt edges."
                        )
                    head_length = (prompt_budget + 1) // 2
                    tail_length = prompt_budget // 2
                    truncated_context = context_enc[:head_length]
                    if tail_length:
                        truncated_context += context_enc[-tail_length:]
                    inp = truncated_context + continuation_enc
                    ctxlen = len(truncated_context)
                    eval_logger.warning(
                        "Prompt exceeded the %d-token input budget; "
                        "middle-truncated prompt from %d to %d tokens.",
                        self.max_length,
                        len(context_enc),
                        len(truncated_context),
                    )
                else:
                    # Preserve the existing left-truncation behavior for other tasks.
                    inp = (context_enc + continuation_enc)[-self.max_length :]
                    if len(inp) < len(context_enc + continuation_enc):
                        eval_logger.warning(
                            "Context length (%d) + continuation length (%d) > "
                            "max_length (%d). Left truncating context.",
                            len(context_enc),
                            len(continuation_enc),
                            self.max_length,
                        )
                    ctxlen = len(context_enc) - max(
                        0,
                        len(context_enc) + len(continuation_enc) - self.max_length,
                    )

                # String-based APIs decode these tokens in create_message before
                # sending them. Decoding is not necessarily lossless for the
                # tokenizer, so base the budget and prompt boundary on the text
                # that will actually be sent.
                validate_string_context = (
                    self.longbench_truncation_stats is not None
                    or self.loglikelihood_context_overflow_explicit
                )
                if (
                    not self.tokenized_requests
                    and self.tokenizer is not None
                    and validate_string_context
                ):
                    sent_text = self.decode_batch([inp])[0]
                    sent_tokens = self.tok_encode(sent_text)
                    retokenized_was_truncated = len(sent_tokens) > self.max_length
                    if len(sent_tokens) > self.max_length:
                        if self.loglikelihood_context_overflow == "error":
                            raise ValueError(
                                f"Loglikelihood input has {len(sent_tokens)} tokens, "
                                f"exceeding the {self.max_length}-token input budget "
                                "after decoding and re-tokenizing. No truncated "
                                "request was sent."
                            )
                        if self.loglikelihood_context_overflow == "middle":
                            continuation = (
                                cache_key[1] if isinstance(cache_key, tuple) else ""
                            )
                            sent_tokens, sent_text = (
                                self._middle_truncate_string_request(
                                    sent_text, continuation
                                )
                            )
                        else:
                            # Preserve legacy left truncation for the explicit
                            # `truncate` policy.
                            sent_tokens = sent_tokens[-self.max_length :]

                    seen_inputs = set()
                    while True:
                        sent_text = self.decode_batch([sent_tokens])[0]
                        final_length = len(self.tok_encode(sent_text))
                        if final_length <= self.max_length:
                            break
                        if self.loglikelihood_context_overflow == "error":
                            raise ValueError(
                                f"Final loglikelihood input has {final_length} tokens, "
                                f"exceeding the {self.max_length}-token input budget "
                                "after decoding and re-tokenizing. No request was sent."
                            )

                        if self.loglikelihood_context_overflow == "middle":
                            continuation = (
                                cache_key[1] if isinstance(cache_key, tuple) else ""
                            )
                            next_tokens, sent_text = (
                                self._middle_truncate_string_request(
                                    sent_text, continuation
                                )
                            )
                        else:
                            next_tokens = self.tok_encode(sent_text)[
                                -self.max_length :
                            ]

                        current_input = tuple(sent_tokens)
                        if (
                            current_input in seen_inputs
                            or tuple(next_tokens) == current_input
                        ):
                            raise ValueError(
                                "Could not fit the decoded loglikelihood input within "
                                "the token budget; no request was sent."
                            )
                        seen_inputs.add(current_input)
                        sent_tokens = next_tokens
                        retokenized_was_truncated = True

                    inp = sent_tokens
                    continuation = cache_key[1] if isinstance(cache_key, tuple) else ""
                    if continuation and sent_text.endswith(continuation):
                        prompt_text = sent_text[: -len(continuation)]
                        ctxlen = len(self._encode_pair(prompt_text, continuation)[0])
                    else:
                        ctxlen = min(ctxlen, len(inp))
                    was_truncated = was_truncated or retokenized_was_truncated

                if was_truncated and self.longbench_truncation_stats is not None:
                    if sample_id:
                        example_key = json.dumps(sample_id, separators=(",", ":"))
                        self.longbench_truncation_stats[
                            "truncated_example_ids"
                        ].setdefault(example_key, True)
                    self.longbench_truncation_stats["truncated_requests"] += 1

                inputs.append(inp)
                ctxlens.append(ctxlen)
                cache_keys.append(cache_key)
        return inputs, ctxlens, cache_keys

    async def get_batched_requests(
        self,
        requests: list,
        cache_keys: list,
        *,
        generate: bool = True,
        ctxlens: List[int] = None,
        **kwargs,
    ) -> Union[List[List[str]], List[List[Tuple[float, bool]]]]:
        ctxlens = ctxlens if ctxlens else [None] * len(requests)
        conn = TCPConnector(
            limit=self._concurrent,
            ssl=self._ssl_context if self._ssl_context is not None else self.verify_certificate,
        )
        async with ClientSession(
            connector=conn, timeout=ClientTimeout(total=self.timeout)
        ) as session:
            retry_: Callable[..., Awaitable[Any]] = retry(
                stop=stop_after_attempt(self.max_retries),
                wait=wait_exponential(multiplier=0.5, min=1, max=10),
                reraise=True,
            )(self.amodel_call)
            # Create tasks for each batch of request
            tasks = [
                asyncio.create_task(
                    retry_(
                        session=session,
                        messages=message,
                        cache_keys=cache_key,
                        generate=generate,
                        ctxlens=ctxlen,
                        **kwargs,
                    )
                )
                for message, cache_key, ctxlen in zip(
                    chunks(requests, n=self._batch_size),
                    chunks(cache_keys, n=self._batch_size),
                    chunks(ctxlens, n=self._batch_size),
                )
            ]

            return await tqdm_asyncio.gather(*tasks, desc="Requesting API")

    def _loglikelihood_tokens(self, requests, **kwargs) -> List[Tuple[float, bool]]:
        assert self.tokenizer is not None, (
            "Tokenizer is required for loglikelihood tasks to compute context lengths."
        )
        res = []

        def _collate(req: LogLikelihoodInputs):
            """Defines the key for the sorted method"""
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end

            toks = req[1] + req[2]
            return -len(toks), tuple(toks)

        re_ord = Collator(
            requests,
            sort_fn=_collate,
            group_by=None,
        )
        # if concurrent then we'll batch in the async context
        chunked = re_ord.get_batched(n=self._batch_size if self._concurrent <= 1 else 0)
        if self._concurrent <= 1:
            pbar = tqdm(desc="Requesting API", total=len(requests))
            for chunk in chunked:
                inputs, ctxlens, cache_keys = self.batch_loglikelihood_requests([chunk])

                outputs = retry(
                    stop=stop_after_attempt(self.max_retries),
                    wait=wait_exponential(multiplier=0.5, min=1, max=10),
                    reraise=True,
                )(self.model_call)(messages=inputs, generate=False)
                if isinstance(outputs, dict):
                    outputs = [outputs]
                for answer_, cache_key in zip(
                    self.parse_logprobs(
                        outputs=outputs, tokens=inputs, ctxlens=ctxlens
                    ),
                    cache_keys,
                ):
                    if answer_ is not None:
                        res.append(answer_)
                        # cache requests that aren't from a loglikelihood_rolling request
                        if cache_key is not None:
                            self.cache_hook.add_partial(
                                "loglikelihood", cache_key, answer_
                            )
                        pbar.update(1)
        else:
            inputs, ctxlens, cache_keys = self.batch_loglikelihood_requests(chunked)
            res = itertools.chain.from_iterable(
                asyncio.run(
                    self.get_batched_requests(
                        inputs, cache_keys, generate=False, ctxlens=ctxlens
                    )
                )
            )

        return re_ord.get_original(res)

    def generate_until(
        self, requests: List[Instance], disable_tqdm: bool = False
    ) -> List[str]:
        res = []

        def _collate_gen(_requests):
            # sort by the length of the non-tokenized contexts
            return -len(_requests[0])

        # Let the API deal with tokenization
        requests, all_gen_kwargs = zip(*(req.args for req in requests))
        if self.tokenized_requests:
            encodings_list = self.tok_encode(
                requests, add_special_tokens=self.add_bos_token
            )
        else:
            encodings_list = [None] * len(requests)
        requests = [
            (a, b, c) for a, b, c in zip(requests, all_gen_kwargs, encodings_list)
        ]

        re_ord = Collator(
            requests,
            sort_fn=_collate_gen,
            group_by="gen_kwargs",
        )
        chunked = re_ord.get_batched(
            n=self._batch_size if self._concurrent <= 1 else 0, batch_fn=None
        )
        if self._concurrent <= 1:
            pbar = tqdm(desc="Requesting API", total=len(requests))
            for chunk in chunked:
                contexts, all_gen_kwargs, encodings_list = zip(*chunk)
                if self.tokenized_requests:
                    max_gen_toks = all_gen_kwargs[0].get(
                        "max_gen_toks", self._max_gen_toks
                    )
                    max_context_len = self.max_length - max_gen_toks

                    encodings_list = [x[-max_context_len:] for x in encodings_list]

                    if any(
                        len(x) + max_gen_toks > self.max_length for x in encodings_list
                    ):
                        eval_logger.warning(
                            f"Some contexts exceeded (max length: ({self.max_length}) - max_gen_toks: ({max_gen_toks}). They were left truncated."
                        )
                else:
                    eval_logger.info(
                        "Tokenized requests are disabled. Context + generation length is not checked."
                    )
                req = encodings_list if self.tokenized_requests else contexts
                outputs = retry(
                    stop=stop_after_attempt(self.max_retries),
                    wait=wait_exponential(multiplier=0.5, min=1, max=10),
                    reraise=True,
                )(self.model_call)(
                    messages=req,
                    generate=True,
                    gen_kwargs=copy.deepcopy(all_gen_kwargs[0]),
                )
                for generated_text, context in zip(
                    self.parse_generations(
                        outputs=outputs,
                        contexts=contexts,
                    ),
                    contexts,
                ):
                    if generated_text is not None:
                        res.append(generated_text)

                        # partial caching
                        if context is not None:
                            self.cache_hook.add_partial(
                                "generate_until",
                                (context, all_gen_kwargs[0]),
                                generated_text,
                            )
                            pbar.update(1)
        else:
            for chunk in chunked:
                contexts, all_gen_kwargs, encodings_list = zip(*chunk)
                if self.tokenized_requests:
                    max_gen_toks = all_gen_kwargs[0].get(
                        "max_gen_toks", self._max_gen_toks
                    )
                    max_context_len = self.max_length - max_gen_toks

                    encodings_list = [x[-max_context_len:] for x in encodings_list]

                    if any(
                        len(x) + max_gen_toks > self.max_length for x in encodings_list
                    ):
                        eval_logger.warning(
                            f"Some contexts exceeded (max length: ({self.max_length}) - max_gen_toks ({max_gen_toks}). They were left truncated."
                        )
                else:
                    eval_logger.info(
                        "Tokenized requests are disabled. Context + generation length is not checked."
                    )
                req = encodings_list if self.tokenized_requests else contexts
                results = itertools.chain.from_iterable(
                    asyncio.run(
                        self.get_batched_requests(
                            req,
                            cache_keys=[(ctx, all_gen_kwargs[0]) for ctx in contexts],
                            generate=True,
                            gen_kwargs=copy.deepcopy(all_gen_kwargs[0]),
                        )
                    )
                )
                res.extend(results)

        return re_ord.get_original(res)

    def loglikelihood_rolling(
        self, requests: List[Instance], disable_tqdm: bool = False
    ) -> List[float]:
        loglikelihoods = []

        for (string,) in tqdm([req.args for req in requests], disable=disable_tqdm):
            rolling_token_windows = list(
                map(
                    utils.make_disjoint_window,
                    utils.get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.prefix_token_id,
                        # max_seq_len - (1 for context)
                        max_seq_len=self.max_length - 1,
                        context_len=1,
                    ),
                )
            )

            # TODO: Right now, we pass single EOT token to the Encoder and the full context to the decoder, in seq2seq case
            rolling_token_windows = [(None,) + x for x in rolling_token_windows]

            string_nll = self._loglikelihood_tokens(
                rolling_token_windows,
                disable_tqdm=True,
            )

            # discard is_greedy
            string_nll = [x[0] for x in string_nll]

            string_nll = sum(string_nll)
            loglikelihoods.append(string_nll)

            # cache this loglikelihood_rolling request
            self.cache_hook.add_partial("loglikelihood_rolling", (string,), string_nll)
        return loglikelihoods
