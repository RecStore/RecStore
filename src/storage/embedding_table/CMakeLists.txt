# Embedding-table semantics live below the framework bindings so a new KV
# engine, index or value store can be selected through BaseKVConfig without
# changing the Python adapter.
add_library(embedding_table STATIC
  indexed_embedding_table.cc
  indexed_embedding_table_lookup.cc
  indexed_embedding_table_checkpoint.cc
  row_optimizer.cc
)
target_link_libraries(embedding_table PUBLIC
  base
  Folly::folly
  OpenMP::OpenMP_CXX
)
