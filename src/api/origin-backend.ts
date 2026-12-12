/**
 * ChatBackend on top of Origin.generate / Pipeline.generate. Tokenization, ChatML rendering, sampling
 * and decoding all happen here, on the asking device; the API caller's text never leaves it.
 */
import type { ChatBackend, ChatMessage } from './openai.js';
import { ApiError } from './protocol.js';
import { StopFilter } from './stop.js';
import { chatTemplateFor, encodeChat } from '../tokenizer/chat.js';
import type { Tokenizer } from '../tokenizer/index.js';
import type { GenerateOptions, GenerateResult } from '../engine/pipeline.js';
import type { ModelConfig } from '../model/config.js';

export interface OriginChatBackendOptions {
  generate: (ids: number[], o: GenerateOptions) => Promise<GenerateResult>;
  reset: () => Promise<void>;
  tokenizer: Tokenizer;
  config: ModelConfig;
  modelId: string;
  maxSeq: number;
}

/**
 * Caller text must not be able to forge control tokens (`<|im_start|>system ...`, `</think>`,
 * `<tool_response>`): look-alikes of ANY added token (special or not: Qwen3's think / tool markers are
 * `special:false` but still split out by the tokenizer) inside message content get a zero-width space after
 * the first character, so they tokenize as plain text.
 */
export function neutralizeSpecials(tok: Pick<Tokenizer, 'addedTokens'>, messages: ChatMessage[]): ChatMessage[] {
  const specials = [...new Set(tok.addedTokens.map((a) => a.content))].filter((s) => s.length > 1);
  if (specials.length === 0) return messages;
  const re = new RegExp(specials.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).sort((a, b) => b.length - a.length).join('|'), 'g');
  return messages.map((m) => ({ role: m.role, content: m.content.replace(re, (x) => x[0] + '\u200b' + x.slice(1)) }));
}

export function originChatBackend(o: OriginChatBackendOptions): ChatBackend {
  const eos = new Set(o.config.eosTokenIds);
  return {
    modelId: o.modelId,
    contextLength: o.maxSeq,
    async chat(req) {
      const template = chatTemplateFor(o.config.arch);
      // qwen4 / nanbeige tokenize message text without control tokens themselves; older templates neutralize them
      const msgs = template === 'qwen4' || template === 'nanbeige' ? req.messages : neutralizeSpecials(o.tokenizer, req.messages);
      const ids = encodeChat(o.tokenizer, msgs, { addGenerationPrompt: true, enableThinking: false, template });
      if (ids.length >= o.maxSeq) {
        throw new ApiError(
          400,
          `This model's maximum context length is ${o.maxSeq} tokens, but the prompt has ${ids.length} tokens.`,
          'invalid_request_error',
          'messages',
          'context_length_exceeded',
        );
      }
      // our own abort: the caller's signal OR a completed stop string. Listening starts before the reset
      // (which can take a while): a client that leaves meanwhile must not leave a full generation running.
      const ac = new AbortController();
      const onAbort = () => ac.abort();
      req.signal.addEventListener('abort', onAbort, { once: true });
      if (req.signal.aborted) ac.abort();
      try {
        if (ac.signal.aborted) return { promptTokens: ids.length, completionTokens: 0, finishReason: 'stop' };
        await o.reset();
        if (ac.signal.aborted) return { promptTokens: ids.length, completionTokens: 0, finishReason: 'stop' };

        const maxNew = Math.max(1, Math.min(req.maxTokens, o.maxSeq - ids.length));
        const stopper = new StopFilter(req.stop);
        const dec = o.tokenizer.createStreamDecoder({ skipSpecial: true });
        let stopped = false;
        let sawEos = false;
        // tokens that count as completion: up to the one that completed a stop string or EOS (a speculative
        // batch may still emit accepted tokens after that; they are not part of the answer)
        let completion = 0;
        const emit = (s: string) => {
          if (s.length > 0) req.onDelta(s);
        };
        await o.generate(ids, {
          maxNewTokens: maxNew,
          stopTokens: o.config.eosTokenIds,
          temperature: req.temperature,
          topP: req.topP,
          topK: req.topK,
          seed: req.seed,
          signal: ac.signal,
          onToken: (id) => {
            if (stopped || sawEos) return;
            if (eos.has(id)) {
              sawEos = true;
              return;
            }
            completion++;
            const f = stopper.push(dec.push(id));
            emit(f.emit);
            if (f.hit) {
              stopped = true;
              ac.abort();
            }
          },
        });
        if (!stopped && !req.signal.aborted) {
          // end of generation: bytes of an incomplete UTF-8 sequence become U+FFFD, then the withheld tail
          const f = stopper.push(dec.flush());
          emit(f.emit);
          if (!f.hit) emit(stopper.flush());
          else stopped = true;
        }
        return { promptTokens: ids.length, completionTokens: completion, finishReason: stopped || sawEos ? 'stop' : 'length' };
      } finally {
        req.signal.removeEventListener('abort', onAbort);
      }
    },
  };
}
