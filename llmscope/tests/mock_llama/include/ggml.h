#pragma once
#include <cstdint>
#include <cstddef>
#define GGML_MAX_DIMS 4
#define GGML_MAX_SRC  10
#define GGML_MAX_NAME 64
enum ggml_type {
  GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
  GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
  GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
  GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_K
};
enum ggml_op { GGML_OP_NONE, GGML_OP_MUL_MAT };
typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
struct ggml_tensor {
  enum ggml_type type;
  enum ggml_op   op;
  int64_t        ne[GGML_MAX_DIMS];
  size_t         nb[GGML_MAX_DIMS];
  void*          data;
  ggml_backend_buffer_t buffer;
  struct ggml_tensor* src[GGML_MAX_SRC];
  char           name[GGML_MAX_NAME];
};
extern "C" {
int64_t ggml_nelements(const struct ggml_tensor* t);
size_t  ggml_nbytes(const struct ggml_tensor* t);
bool    ggml_is_contiguous(const struct ggml_tensor* t);
const char* ggml_op_name(enum ggml_op op);
const char* ggml_type_name(enum ggml_type t);
}
