#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
typedef int32_t llama_token;
struct llama_model;
struct llama_context;
struct llama_vocab;
struct llama_sampler;
struct llama_sampler_chain_params { int dummy; };
struct llama_model_params { int n_gpu_layers; };
struct llama_context_params {
  uint32_t n_ctx; uint32_t n_batch; int n_threads; int n_threads_batch;
  ggml_backend_sched_eval_callback cb_eval; void* cb_eval_user_data;
};
struct llama_batch { int32_t n_tokens; llama_token* token; };
extern "C" {
void llama_backend_init(void);
void llama_backend_free(void);
struct llama_model_params   llama_model_default_params(void);
struct llama_context_params llama_context_default_params(void);
struct llama_sampler_chain_params llama_sampler_chain_default_params(void);
struct llama_model*   llama_model_load_from_file(const char* path, struct llama_model_params p);
const  struct llama_vocab* llama_model_get_vocab(const struct llama_model* m);
struct llama_context* llama_init_from_model(struct llama_model* m, struct llama_context_params p);
void   llama_free(struct llama_context* c);
void   llama_model_free(struct llama_model* m);
struct llama_sampler* llama_sampler_chain_init(struct llama_sampler_chain_params p);
void   llama_sampler_chain_add(struct llama_sampler* chain, struct llama_sampler* smpl);
struct llama_sampler* llama_sampler_init_greedy(void);
void   llama_sampler_free(struct llama_sampler* s);
llama_token llama_sampler_sample(struct llama_sampler* s, struct llama_context* c, int32_t idx);
bool   llama_vocab_is_eog(const struct llama_vocab* v, llama_token t);
int32_t llama_tokenize(const struct llama_vocab* v, const char* text, int32_t text_len,
                       llama_token* tokens, int32_t n_max, bool add_special, bool parse_special);
int32_t llama_token_to_piece(const struct llama_vocab* v, llama_token t, char* buf,
                             int32_t length, int32_t lstrip, bool special);
struct llama_batch llama_batch_get_one(llama_token* tokens, int32_t n_tokens);
int32_t llama_decode(struct llama_context* c, struct llama_batch b);
}
