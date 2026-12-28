if(NOT TARGET Folly::folly)
    find_package(folly REQUIRED)
endif()
find_package(ZLIB REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

function(add_python_unittest _name)
    add_test(
        NAME ${_name}
        COMMAND ${Python3_EXECUTABLE} -m unittest ${ARGN}
    )
    set_tests_properties(
        ${_name}
        PROPERTIES
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    )
endfunction()

# Python unittests under recstore/unittest import the package as recstore.*,
# so they need src/python/pytorch on PYTHONPATH; the working directory stays at
# the repo root so model_zoo.* and tools.* imports keep working.
function(add_recstore_unittest _name)
    add_test(
        NAME ${_name}
        COMMAND ${Python3_EXECUTABLE} -m unittest ${ARGN}
    )
    set_tests_properties(
        ${_name}
        PROPERTIES
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/src/python/pytorch;PYTHONDONTWRITEBYTECODE=1"
    )
endfunction()

add_subdirectory(small_tests)
add_subdirectory(server_mgr)

# add_executable(test_f14_slab
#     test_f14_slab.cpp 
# )

# target_link_libraries(test_f14_slab PUBLIC
#     ${FOLLY_LIBRARIES}
#     mimalloc-static
# )

# target_compile_options(test_f14_slab PUBLIC -msse -msse2 -msse3 -msse4)

add_executable(test_hash_map
    test_hash_map.cpp 
)

target_compile_options(test_hash_map PUBLIC -fopenmp)

target_link_libraries(test_hash_map PUBLIC -fopenmp Folly::folly)


add_executable(coroutine 
    coroutine.cpp
)

target_link_libraries(coroutine PUBLIC
    ${BOOST_LIBRARIES}
    boost_context
    boost_coroutine
    glog
)

add_executable(test_extendible_hash test_extendible_hash.cpp)
target_link_libraries(test_extendible_hash PUBLIC
    extendible_hash 
    base 
    gtest 
    gtest_main 
    pthread
    base_memory
)
add_test(NAME test_extendible_hash COMMAND test_extendible_hash)

add_executable(test_io_backend test_io_backend.cpp)
target_link_libraries(test_io_backend PUBLIC
    io_backend
    base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_io_backend COMMAND test_io_backend)

add_executable(test_ssd_allocators test_ssd_allocators.cpp)
target_link_libraries(test_ssd_allocators PUBLIC
    base
    gtest
    gtest_main
    boost_context
    boost_coroutine
    pthread
)
add_test(NAME test_ssd_allocators COMMAND test_ssd_allocators)

add_executable(test_ssd_layout test_ssd_layout.cpp)
target_link_libraries(test_ssd_layout PUBLIC
    ssd_layout
    gtest
    gtest_main
    pthread
)
add_test(NAME test_ssd_layout COMMAND test_ssd_layout)

add_executable(test_cceh
    test_cceh.cpp
)
target_link_libraries(test_cceh PUBLIC
    cceh
    base
    io_backend
    boost_context
    boost_coroutine
    gtest
    gtest_main
    pthread
)
add_test(NAME test_cceh COMMAND test_cceh)
set_tests_properties(test_cceh PROPERTIES
    LABELS "storage;slow"
    TIMEOUT 600
    RUN_SERIAL TRUE
)

add_executable(test_ssd_static_layout_value_store
    test_ssd_static_layout_value_store.cpp)
target_link_libraries(test_ssd_static_layout_value_store PUBLIC
    base
    base_memory
    ps_common
    kv_engine
    gtest
    gtest_main
    boost_context
    boost_coroutine
    pthread
    TBB::tbb
)
add_test(NAME test_ssd_static_layout_value_store
         COMMAND test_ssd_static_layout_value_store)

add_executable(test_r2_allocator test_r2_allocator.cpp)
target_link_libraries(test_r2_allocator PUBLIC
    base_memory
    gtest
    gtest_main
    pthread
)
add_test(NAME test_r2_allocator COMMAND test_r2_allocator)

add_executable(test_io_uring_test_utils test_io_uring_test_utils.cpp)
target_link_libraries(test_io_uring_test_utils PUBLIC
    gtest
    gtest_main
    iouring_backend
    pthread
)
add_test(NAME test_io_uring_test_utils COMMAND test_io_uring_test_utils)

add_executable(test_config test_config.cpp)
target_link_libraries(test_config PUBLIC
    base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_config COMMAND test_config)

add_executable(test_rectensor test_rectensor.cpp)
target_link_libraries(test_rectensor PUBLIC
    base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_rectensor COMMAND test_rectensor)

add_executable(test_parameter_compress test_parameter_compress.cpp)
target_link_libraries(test_parameter_compress PUBLIC
    base
    ps_base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_parameter_compress COMMAND test_parameter_compress)

add_executable(test_sparse_gradient_commit test_sparse_gradient_commit.cpp)
target_link_libraries(test_sparse_gradient_commit PUBLIC base gtest gtest_main pthread)
add_test(NAME test_sparse_gradient_commit COMMAND test_sparse_gradient_commit)

add_executable(test_framework_op_runtime test_framework_op_runtime.cpp)
target_link_libraries(test_framework_op_runtime PRIVATE base glog gtest gtest_main pthread)
add_test(NAME test_framework_op_runtime COMMAND test_framework_op_runtime)

# The BagPipe policy test uses only the standard library and GoogleTest.
add_executable(test_bagpipe_metadata test_bagpipe_metadata.cpp)
target_link_libraries(test_bagpipe_metadata PRIVATE gtest gtest_main)
add_test(NAME test_bagpipe_metadata COMMAND test_bagpipe_metadata)

# Single-shard listen-address selection shared by the gRPC and bRPC servers.
add_executable(test_shard_endpoint test_shard_endpoint.cpp)
target_link_libraries(test_shard_endpoint PRIVATE base gtest gtest_main pthread)
add_test(NAME test_shard_endpoint COMMAND test_shard_endpoint)

add_executable(test_optimizer test_optimizer.cpp)
target_link_libraries(test_optimizer PUBLIC
    sparse_tensor
    base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_optimizer COMMAND test_optimizer)

# AdamW/AdaGrad persistence against the real composite engine.
add_executable(test_optimizer_kv test_optimizer_kv.cpp)
target_link_libraries(test_optimizer_kv PUBLIC
    extendible_hash
    base
    base_memory
    ps_common
    kv_engine
    sparse_tensor
    gtest
    gtest_main
    pthread
    TBB::tbb
)
add_test(NAME test_optimizer_kv COMMAND test_optimizer_kv)

add_executable(test_shm_file test_shm_file.cpp)
target_link_libraries(test_shm_file PUBLIC
    base
    base_memory
    gtest
    gtest_main
    pthread
)
add_test(NAME test_shm_file COMMAND test_shm_file)

add_executable(test_concurrent_slab_memory_pool test_concurrent_slab_memory_pool.cpp)
target_link_libraries(test_concurrent_slab_memory_pool PUBLIC
    base
    base_memory
    gtest
    gtest_main
    pthread
)
add_test(NAME test_concurrent_slab_memory_pool COMMAND test_concurrent_slab_memory_pool)

add_executable(test_persist_loop_slab_allocator test_persist_loop_slab_allocator.cpp)
target_link_libraries(test_persist_loop_slab_allocator PUBLIC
    base
    base_memory
    gtest
    gtest_main
    pthread
)
add_test(NAME test_persist_loop_slab_allocator COMMAND test_persist_loop_slab_allocator)

add_executable(test_memory_tls_lifecycle test_memory_tls_lifecycle.cpp)
target_link_libraries(test_memory_tls_lifecycle PUBLIC
    base
    base_memory
    gtest
    gtest_main
    pthread
)
add_test(NAME test_memory_tls_lifecycle COMMAND test_memory_tls_lifecycle)

set(RECSTORE_KVENGINE_TEST_DEFS)
if(TARGET fasterkv_backend)
    list(APPEND RECSTORE_KVENGINE_TEST_DEFS RECSTORE_TEST_ENABLE_FASTERKV_ENGINE)
endif()
if(TARGET hps_backend_support)
    list(APPEND RECSTORE_KVENGINE_TEST_DEFS RECSTORE_TEST_ENABLE_HPS_ENGINE)
endif()

add_executable(test_kvengine
    test_kvengine.cpp
)
target_compile_definitions(test_kvengine PRIVATE ${RECSTORE_KVENGINE_TEST_DEFS})
target_link_libraries(test_kvengine PUBLIC
    extendible_hash
    base
    base_memory
    ps_common
    ps_base
    kv_engine
    sparse_tensor
    gtest
    gtest_main
    pthread
    TBB::tbb
)
add_test(NAME test_kvengine COMMAND test_kvengine)

add_executable(test_indexed_flat_read test_indexed_flat_read.cc)
target_link_libraries(test_indexed_flat_read PUBLIC
    extendible_hash
    base
    base_memory
    kv_engine
    pthread
    TBB::tbb
)
add_test(NAME test_indexed_flat_read COMMAND test_indexed_flat_read
    "${CMAKE_CURRENT_BINARY_DIR}/indexed_flat_read")

add_executable(test_indexed_embedding_table test_indexed_embedding_table.cpp)
target_link_libraries(test_indexed_embedding_table PUBLIC
    embedding_table
    kv_engine
    base
    base_memory
    extendible_hash
    Folly::folly
    OpenMP::OpenMP_CXX
    pthread
)
add_test(NAME test_indexed_embedding_table COMMAND test_indexed_embedding_table)

add_executable(test_kvengine_checkpoint test_kvengine_checkpoint.cpp)
target_link_libraries(test_kvengine_checkpoint PUBLIC
    extendible_hash
    base
    base_memory
    ps_common
    kv_engine
    gtest
    gtest_main
    pthread
    TBB::tbb
)
add_test(NAME test_kvengine_checkpoint COMMAND test_kvengine_checkpoint)

add_executable(test_checkpoint_migrate
    test_checkpoint_migrate.cpp
    ${PROJECT_SOURCE_DIR}/src/ps/checkpoint/checkpoint_migrate.cc
)
target_link_libraries(test_checkpoint_migrate PUBLIC
    base
    base_memory
    ps_common
    kv_engine
    gtest
    gtest_main
    pthread
    TBB::tbb
)
add_test(NAME test_checkpoint_migrate COMMAND test_checkpoint_migrate)
set_tests_properties(test_checkpoint_migrate PROPERTIES LABELS "ps_unit" TIMEOUT 120)

add_executable(test_checkpoint_restore test_checkpoint_restore.cpp)
target_link_libraries(test_checkpoint_restore PUBLIC
    base
    gtest
    gtest_main
)
add_test(NAME test_checkpoint_restore COMMAND test_checkpoint_restore)
set_tests_properties(test_checkpoint_restore PROPERTIES LABELS "ps_unit")

# End-to-end crash recovery: save a checkpoint, SIGKILL the PS, start it again
# from the same config, and verify the rows plus one more SGD step. The driver
# starts the built gRPC server itself and rewrites the value path so it does not
# share /dev/shm state with other runs.
add_test(
    NAME recstore_checkpoint_restart_smoke
    COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/src/test/scripts/recstore_checkpoint_restart_smoke.py
        --base-config ${PROJECT_SOURCE_DIR}/recstore_config.json
        --run-dir ${CMAKE_CURRENT_BINARY_DIR}/checkpoint_restart_smoke
        --ps-binary $<TARGET_FILE:grpc_ps_server>
)
set_tests_properties(
    recstore_checkpoint_restart_smoke
    PROPERTIES
    LABELS "ps_integration;checkpoint"
    TIMEOUT 180
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/src/python/pytorch;PYTHONDONTWRITEBYTECODE=1"
)

# #400 regression: two AdamW tables with distinct table_id must keep separate
# parameter/moment/step rows, and a checkpoint restart must bring back each
# table's state and step counter (bias correction at step 4, not step 1).
add_test(
    NAME recstore_adamw_multi_table_restart_smoke
    COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/src/test/scripts/adamw_multi_table_restart_smoke.py
        --base-config ${PROJECT_SOURCE_DIR}/recstore_config.json
        --run-dir ${CMAKE_CURRENT_BINARY_DIR}/adamw_multi_table_restart_smoke
        --ps-binary $<TARGET_FILE:grpc_ps_server>
)
set_tests_properties(
    recstore_adamw_multi_table_restart_smoke
    PROPERTIES
    LABELS "ps_integration;checkpoint;adamw"
    TIMEOUT 180
    RUN_SERIAL TRUE
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/src/python/pytorch;PYTHONDONTWRITEBYTECODE=1"
)

add_executable(test_petkv_unsupported test_petkv_unsupported.cpp)
target_link_libraries(test_petkv_unsupported PUBLIC
    kv_engine
    base
    base_memory
    gtest
    gtest_main
    pthread
)
add_test(NAME test_petkv_unsupported COMMAND test_petkv_unsupported)
set_tests_properties(test_petkv_unsupported PROPERTIES TIMEOUT 60)

if(TARGET hps_backend_support)
    add_executable(test_hps_recstore_backend
        test_hps_recstore_backend.cpp
    )
    target_link_libraries(test_hps_recstore_backend PUBLIC
        base_memory
        hps_backend_support
        gtest
        gtest_main
        pthread
    )
    add_test(NAME test_hps_recstore_backend COMMAND test_hps_recstore_backend)
else()
    message(STATUS
        "Skipping test_hps_recstore_backend: HPS is disabled or unavailable."
    )
endif()

if(TARGET rocksdb-shared)
    add_executable(test_raw_rocksdb_backend
        test_raw_rocksdb_backend.cpp
        ${PROJECT_SOURCE_DIR}/src/storage/external/hps/raw_rocksdb.cc
    )
    target_include_directories(test_raw_rocksdb_backend PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/third_party/HugeCTR/third_party/rocksdb/include
    )
    target_link_libraries(test_raw_rocksdb_backend PUBLIC
        rocksdb-shared
        gtest
        gtest_main
        pthread
    )
    add_test(NAME test_raw_rocksdb_backend COMMAND test_raw_rocksdb_backend)
else()
    message(STATUS "Skipping test_raw_rocksdb_backend: rocksdb-shared target is unavailable.")
endif()

if(TARGET fasterkv_backend)
    add_executable(test_fasterkv_backend
        test_fasterkv_backend.cpp
    )
    target_include_directories(test_fasterkv_backend PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
    )
    target_link_libraries(test_fasterkv_backend PUBLIC
        fasterkv_backend
        gtest
        gtest_main
        pthread
    )
    add_test(NAME test_fasterkv_backend COMMAND test_fasterkv_backend)
else()
    message(STATUS
        "Skipping test_fasterkv_backend: fasterkv_backend target is unavailable."
    )
endif()

set(RECSTORE_EXTERNAL_KV_ENGINE_TEST_ENABLED OFF)
set(RECSTORE_EXTERNAL_KV_ENGINE_TEST_LIBS
    kv_engine
    gtest
    gtest_main
    pthread
)
set(RECSTORE_EXTERNAL_KV_ENGINE_TEST_DEFS)
if(TARGET detable_plugin_api)
    add_library(test_dynamic_kv_plugin MODULE test_dynamic_kv_plugin.cc)
    target_link_libraries(test_dynamic_kv_plugin PRIVATE detable_plugin_api)
    set(RECSTORE_EXTERNAL_KV_ENGINE_TEST_ENABLED ON)
    list(APPEND RECSTORE_EXTERNAL_KV_ENGINE_TEST_DEFS
        RECSTORE_TEST_ENABLE_DETABLE_ENGINE)
endif()
if(TARGET fasterkv_backend)
    set(RECSTORE_EXTERNAL_KV_ENGINE_TEST_ENABLED ON)
    list(APPEND RECSTORE_EXTERNAL_KV_ENGINE_TEST_DEFS
        RECSTORE_TEST_ENABLE_FASTERKV_ENGINE)
endif()
if(TARGET hps_backend_support)
    set(RECSTORE_EXTERNAL_KV_ENGINE_TEST_ENABLED ON)
    list(APPEND RECSTORE_EXTERNAL_KV_ENGINE_TEST_DEFS
        RECSTORE_TEST_ENABLE_HPS_ENGINE)
endif()
if(RECSTORE_EXTERNAL_KV_ENGINE_TEST_ENABLED)
    add_executable(test_external_kv_engine test_external_kv_engine.cpp)
    target_compile_definitions(test_external_kv_engine PRIVATE
        ${RECSTORE_EXTERNAL_KV_ENGINE_TEST_DEFS}
    )
    if(TARGET test_dynamic_kv_plugin)
        add_dependencies(test_external_kv_engine test_dynamic_kv_plugin)
        target_compile_definitions(test_external_kv_engine PRIVATE
            RECSTORE_TEST_DYNAMIC_KV_PLUGIN_PATH="$<TARGET_FILE:test_dynamic_kv_plugin>"
        )
    endif()
    target_link_libraries(test_external_kv_engine PUBLIC
        ${RECSTORE_EXTERNAL_KV_ENGINE_TEST_LIBS}
    )
    add_test(NAME test_external_kv_engine COMMAND test_external_kv_engine)
endif()

add_executable(test_index test_index.cpp)
target_link_libraries(test_index PUBLIC
    extendible_hash 
    base 
    gtest 
    gtest_main 
    pthread
)
add_test(NAME test_index COMMAND test_index)

add_executable(test_ps_client_factory test_ps_client_factory.cpp)
target_sources(test_ps_client_factory PRIVATE
    ${PROJECT_SOURCE_DIR}/src/framework/common/ps_client_config_adapter.cc
    ${PROJECT_SOURCE_DIR}/src/ps/client_factory.cc
    ${PROJECT_SOURCE_DIR}/src/ps/rdma/rdma_ps_client_adapter.cc
)
target_link_libraries(test_ps_client_factory PUBLIC
    base
    wq_ps_client
    grpc_ps_client
    dist_grpc_ps_client
    brpc_ps_client
    dist_brpc_ps_client
    local_shm_ps_client
    Folly::folly
    gflags
    glog
    gtest
    gtest_main
    pthread
)
target_link_options(test_ps_client_factory PUBLIC -Wl,--no-as-needed)
# bRPC (static libbrpc.a linked into libbrpc_ps_client.so) interposes
# pthread_mutex_* and locates the real glibc one via dlsym(RTLD_NEXT).
# On glibc < 2.34 pthread_mutex_trylock lives only in libpthread, so
# libbrpc_ps_client.so must precede libpthread.so.0 in DT_NEEDED order;
# referencing the .so as a raw link option pins it to the front of the
# link line (CMake places LINK_OPTIONS before libraries and dedup keeps
# the first occurrence).
target_link_options(test_ps_client_factory PRIVATE
    "-Wl,--no-as-needed,$<TARGET_FILE:brpc_ps_client>,--as-needed"
)
add_test(NAME test_ps_client_factory COMMAND test_ps_client_factory)

add_executable(test_rdmaps_client_adapter test_rdmaps_client_adapter.cpp)
target_sources(test_rdmaps_client_adapter PRIVATE
    ${PROJECT_SOURCE_DIR}/src/framework/common/ps_client_config_adapter.cc
    ${PROJECT_SOURCE_DIR}/src/ps/client_factory.cc
    ${PROJECT_SOURCE_DIR}/src/ps/rdma/rdma_ps_client_adapter.cc
)
target_link_libraries(test_rdmaps_client_adapter PUBLIC
    base
    wq_ps_client
    grpc_ps_client
    dist_grpc_ps_client
    brpc_ps_client
    dist_brpc_ps_client
    local_shm_ps_client
    Folly::folly
    gflags
    glog
    gtest
    gtest_main
    pthread
)
target_link_options(test_rdmaps_client_adapter PUBLIC -Wl,--no-as-needed)
# Same bRPC RTLD_NEXT / glibc < 2.34 constraint as test_ps_client_factory:
# pin libbrpc_ps_client.so ahead of libpthread in DT_NEEDED order.
target_link_options(test_rdmaps_client_adapter PRIVATE
    "-Wl,--no-as-needed,$<TARGET_FILE:brpc_ps_client>,--as-needed"
)
add_test(NAME test_rdmaps_client_adapter COMMAND test_rdmaps_client_adapter)

add_executable(test_local_shm_protocol test_local_shm_protocol.cpp)
target_link_libraries(test_local_shm_protocol PUBLIC
    base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_local_shm_protocol COMMAND test_local_shm_protocol)

add_executable(test_local_shm_region test_local_shm_region.cpp)
target_link_libraries(test_local_shm_region PUBLIC
    base
    local_shm_common
    gtest
    gtest_main
    pthread
)
add_test(NAME test_local_shm_region COMMAND test_local_shm_region)

add_executable(test_local_shm_futex test_local_shm_futex.cpp)
target_link_libraries(test_local_shm_futex PUBLIC
    local_shm_common
    gtest
    gtest_main
    pthread
)
add_test(NAME test_local_shm_futex COMMAND test_local_shm_futex)

add_executable(test_local_shm_queue test_local_shm_queue.cpp)
target_link_libraries(test_local_shm_queue PUBLIC
    local_shm_common
    gtest
    gtest_main
    pthread
)
add_test(NAME test_local_shm_queue COMMAND test_local_shm_queue)

add_executable(test_local_shm_ps_client test_local_shm_ps_client.cpp)
target_link_libraries(test_local_shm_ps_client PUBLIC
    base
    local_shm_ps_client
    local_shm_ps_server_runtime
    gtest
    gtest_main
    pthread
    rt
)
add_test(NAME test_local_shm_ps_client COMMAND test_local_shm_ps_client)
set_tests_properties(test_local_shm_ps_client PROPERTIES
    TIMEOUT 30
    RUN_SERIAL TRUE
    RESOURCE_LOCK local_shm_tests
)

if(RECSTORE_BUILD_LOCAL_SHM_BENCH)
    add_executable(bench_local_shm_read_fanout bench_local_shm_read_fanout.cpp)
    target_link_libraries(bench_local_shm_read_fanout PUBLIC
        base
        local_shm_ps_client
        pthread
        rt
    )
endif()

add_executable(test_op_runtime_support test_op_runtime_support.cpp)
target_sources(test_op_runtime_support PRIVATE
    ${PROJECT_SOURCE_DIR}/src/framework/common/op_runtime_support.cc
    ${PROJECT_SOURCE_DIR}/src/framework/common/ps_client_config_adapter.cc
    ${PROJECT_SOURCE_DIR}/src/ps/client_factory.cc
    ${PROJECT_SOURCE_DIR}/src/ps/rdma/rdma_ps_client_adapter.cc
)
target_link_libraries(test_op_runtime_support PUBLIC
    base
    wq_ps_client
    grpc_ps_client
    dist_grpc_ps_client
    brpc_ps_client
    dist_brpc_ps_client
    local_shm_ps_client
    Folly::folly
    gflags
    glog
    gtest
    gtest_main
    pthread
)
add_test(NAME test_op_runtime_support COMMAND test_op_runtime_support)

add_executable(test_op test_op.cpp)
target_sources(test_op PRIVATE
    ${PROJECT_SOURCE_DIR}/src/framework/op.cc
    ${PROJECT_SOURCE_DIR}/src/framework/common/local_shm_kv_client_op.cc
    ${PROJECT_SOURCE_DIR}/src/framework/common/hierkv_local_runtime.cc
    ${PROJECT_SOURCE_DIR}/src/framework/common/local_shm_op_component.cc
    ${PROJECT_SOURCE_DIR}/src/framework/common/op_runtime_support.cc
    ${PROJECT_SOURCE_DIR}/src/framework/common/ps_client_config_adapter.cc
    ${PROJECT_SOURCE_DIR}/src/ps/client_factory.cc
    ${PROJECT_SOURCE_DIR}/src/ps/rdma/rdma_ps_client_adapter.cc
)
target_link_libraries(test_op PUBLIC
    base
    wq_ps_client
    grpc_ps_client
    dist_grpc_ps_client
    brpc_ps_client
    dist_brpc_ps_client
    local_shm_ps_client
    Folly::folly
    gflags
    glog
    gtest
    gtest_main
    pthread
)
add_test(NAME test_op COMMAND test_op)

add_executable(test_local_shm_op_component test_local_shm_op_component.cpp)
target_sources(test_local_shm_op_component PRIVATE
    ${PROJECT_SOURCE_DIR}/src/framework/common/local_shm_op_component.cc
)
target_link_libraries(test_local_shm_op_component PUBLIC
    base
    local_shm_ps_client
    local_shm_ps_server_runtime
    gtest
    gtest_main
    pthread
)
add_test(NAME test_local_shm_op_component COMMAND test_local_shm_op_component)
set_tests_properties(test_local_shm_op_component PROPERTIES
    TIMEOUT 30
    RUN_SERIAL TRUE
    RESOURCE_LOCK local_shm_tests
)

add_python_unittest(
    test_build_tiered_dram_profile_py
    src.test.scripts.test_build_tiered_dram_profile
)

add_python_unittest(
    test_telemetry
    src/test/model_zoo/rs_demo/test_telemetry.py
)
set_tests_properties(
    test_telemetry
    PROPERTIES
    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/src;PYTHONDONTWRITEBYTECODE=1"
    LABELS "python;telemetry"
)

add_recstore_unittest(
    test_e2e_metrics
    src/test/model_zoo/rs_demo/test_e2e_metrics.py
)
set_tests_properties(
    test_e2e_metrics
    PROPERTIES
    LABELS "python;telemetry"
)

add_python_unittest(
    test_check_test_registration
    src/test/scripts/test_check_test_registration.py
)
set_tests_properties(
    test_check_test_registration
    PROPERTIES
    LABELS "meta;python"
)

add_python_unittest(
    test_run_local_shm_mixed_benchmark_py
    src/test/scripts/test_run_local_shm_mixed_benchmark.py
)
set_tests_properties(
    test_run_local_shm_mixed_benchmark_py
    PROPERTIES
    LABELS "local_shm;python"
)

add_python_unittest(
    test_run_local_shm_multi_process_benchmark_py
    src/test/scripts/test_run_local_shm_multi_process_benchmark.py
)
set_tests_properties(
    test_run_local_shm_multi_process_benchmark_py
    PROPERTIES
    LABELS "local_shm;python"
)

add_python_unittest(
    test_run_hierkv_recstore_mixed_benchmark_py
    src/test/scripts/test_run_hierkv_recstore_mixed_benchmark.py
)
set_tests_properties(
    test_run_hierkv_recstore_mixed_benchmark_py
    PROPERTIES
    LABELS "hierkv;python"
)

add_python_unittest(
    test_recstore_config_schema_py
    src/test/scripts/test_recstore_config_schema.py
)
set_tests_properties(
    test_recstore_config_schema_py
    PROPERTIES
    LABELS "config;python"
)

# Guard against test files that never make it into ctest. Deliberately manual
# or pytest-only files live in the script's exemption list with a reason.
add_test(
    NAME test_registration_consistency
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/src/test/scripts/check_test_registration.py
)
set_tests_properties(
    test_registration_consistency
    PROPERTIES
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    LABELS "meta;python"
)

add_python_unittest(
    test_run_ssd_layout_microbench_py
    src/test/scripts/test_run_ssd_layout_microbench.py
)
set_tests_properties(
    test_run_ssd_layout_microbench_py
    PROPERTIES
    LABELS "storage;python"
)

add_python_unittest(
    test_hierkv_python_ops_py
    src.python.pytorch.recstore.unittest.test_kvclient_local_fast_path
    src.python.pytorch.recstore.unittest.test_embeddingbag_single_node_distributed
    src.python.pytorch.recstore.unittest.test_sparse_optimizer_single_node_distributed
)
set_tests_properties(
    test_hierkv_python_ops_py
    PROPERTIES
    LABELS "hierkv;python;integration"
)

# PS lifecycle tests use fake transport; native planning and CUDA math have
# a separate lane so a missing extension cannot silently skip all coverage.
add_python_unittest(
    test_ps_pipeline_py
    recstore.unittest.test_ps_pipeline
    recstore.unittest.test_ps_pipeline_dependency_split
    recstore.unittest.test_ps_owner_merged_pipeline.TestOwnerConstruction
    recstore.unittest.test_ps_owner_merged_pipeline.TestBasePipelineTicketModeGuards
)
set_tests_properties(test_ps_pipeline_py PROPERTIES
    LABELS "python;ps"
    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/src/python/pytorch;RECSTORE_DEFER_OPS_LOAD=1;PYTHONDONTWRITEBYTECODE=1"
    TIMEOUT 120
)
if(TARGET recstore_torch_ops)
    add_python_unittest(
        test_ps_owner_native_py
        recstore.unittest.test_owner_merged_plan
        recstore.unittest.test_owner_merged_math
        recstore.unittest.test_ps_owner_merged_pipeline
    )
    set_tests_properties(test_ps_owner_native_py PROPERTIES
        LABELS "python;ps;torch_ops"
        ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/src/python/pytorch;RECSTORE_DEFER_OPS_LOAD=0;PYTHONDONTWRITEBYTECODE=1"
        RESOURCE_LOCK gpu_tests
        TIMEOUT 300
    )
endif()

add_python_unittest(
    test_kvclient_masked_init_py
    src.python.pytorch.recstore.unittest.test_kvclient_masked_init
)
set_tests_properties(
    test_kvclient_masked_init_py
    PROPERTIES
    LABELS "python;local_shm"
)

add_python_unittest(
    test_sparse_optimizer_config_py
    src.python.pytorch.recstore.unittest.test_sparse_optimizer_config
)
set_tests_properties(
    test_sparse_optimizer_config_py
    PROPERTIES
    LABELS "optimizer;python"
)

add_python_unittest(
    test_sparse_update_mode_guard_py
    src.python.pytorch.recstore.unittest.test_sparse_update_mode_guard
)
set_tests_properties(
    test_sparse_update_mode_guard_py
    PROPERTIES
    LABELS "optimizer;python"
)

if(TARGET recstore_torch_ops)
    add_python_unittest(
        test_hierkv_python_ops_with_torch_ops_py
        src.python.pytorch.recstore.unittest.test_hierkv_integration
        src.python.pytorch.recstore.unittest.test_multi_table_dims
    )
    set_tests_properties(
        test_hierkv_python_ops_with_torch_ops_py
        PROPERTIES
        LABELS "hierkv;python;integration;torch_ops"
    )
else()
    message(STATUS "Skipping HierKV torch ops Python integration tests because recstore_torch_ops is unavailable")
endif()

add_python_unittest(
    test_hierkv_rs_demo_py
    src.test.model_zoo.rs_demo.test_hybrid_dlrm
    src.test.model_zoo.rs_demo.test_recstore_runner
    src.test.model_zoo.rs_demo.test_runner_launcher
)
set_tests_properties(
    test_hierkv_rs_demo_py
    PROPERTIES
    LABELS "hierkv;python;rs_demo"
)

add_python_unittest(
    test_torchrec_kv_fused_preload_py
    src.test.model_zoo.rs_demo.test_fused_preload
)
set_tests_properties(
    test_torchrec_kv_fused_preload_py
    PROPERTIES
    LABELS "python;torchrec_kv"
)

add_python_unittest(
    test_rs_demo_mfu_py
    src.test.model_zoo.rs_demo.test_mfu
)
set_tests_properties(
    test_rs_demo_mfu_py
    PROPERTIES
    LABELS "python;rs_demo"
)

add_python_unittest(
    test_torchrec_dlrm_imports_py
    src/test/scripts/test_torchrec_dlrm_imports.py
)
set_tests_properties(
    test_torchrec_dlrm_imports_py
    PROPERTIES
    LABELS "python;torchrec_kv"
)

# Sparse client, BagPipe, prefetch and optimizer coverage that previously had no
# ctest entry. These are CPU-only fake-transport tests.
add_recstore_unittest(
    test_recstore_client_py
    recstore.unittest.test_bagpipe_cache
    recstore.unittest.test_checkpoint_manifest
    recstore.unittest.test_dist_emb
    recstore.unittest.test_embedding_collection
    recstore.unittest.test_embedding_read_path
    recstore.unittest.test_embeddingbag_prefetch_state
    recstore.unittest.test_kvclient_encode_ids
    recstore.unittest.test_kvclient_native_distributed
    recstore.unittest.test_logical_shard_router
    recstore.unittest.test_prefetch_strict_mode
    recstore.unittest.test_sharded_client_hash
    recstore.unittest.test_sharded_update_async_lr
    recstore.unittest.test_single_node_exchange
)
set_tests_properties(test_recstore_client_py PROPERTIES
    LABELS "python;sparse;bagpipe"
    TIMEOUT 300
)

# These modules import torchrec or its KJT types at module/test scope. The CI
# image does not install torchrec, so register them only where it is available.
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torchrec"
    RESULT_VARIABLE RECSTORE_TORCHREC_IMPORT_RESULT
    OUTPUT_QUIET
    ERROR_QUIET
)
if(RECSTORE_TORCHREC_IMPORT_RESULT EQUAL 0)
    add_recstore_unittest(
        test_recstore_torchrec_py
        recstore.unittest.test_bagpipe_planned
        recstore.unittest.test_fused_prefetch
        recstore.unittest.test_shared_fused_namespace
        recstore.unittest.test_sparse_optimizer_staging
        recstore.unittest.test_step_consistency
    )
    set_tests_properties(test_recstore_torchrec_py PROPERTIES
        LABELS "python;sparse;torchrec"
        TIMEOUT 300
    )
else()
    message(STATUS
        "Skipping test_recstore_torchrec_py: torchrec is unavailable."
    )
endif()

# Multi-round EBC precision harness; pure Python with fake ops.
add_recstore_unittest(
    test_ebc_precision_py
    recstore.unittest.test_ebc_baseline_harness
    recstore.unittest.test_ebc_precision_wrapper
    recstore.unittest.test_ebc_precision_wrapper_config
)
set_tests_properties(test_ebc_precision_py PROPERTIES
    LABELS "python;ebc"
    TIMEOUT 300
)

# GPU-cache client helpers. They skip when CUDA or lib_recstore_ops is missing.
add_recstore_unittest(
    test_gpu_cache_py
    recstore.unittest.test_gpu_cache_hit_only
    recstore.unittest.test_gpu_cache_invalidation
)
set_tests_properties(test_gpu_cache_py PROPERTIES
    LABELS "python;gpu"
    RESOURCE_LOCK gpu_tests
    TIMEOUT 300
)

set(HUGECTR_TENSOR2_HEADER
    ${PROJECT_SOURCE_DIR}/third_party/HugeCTR/HugeCTR/include/tensor2.hpp
)
set(HUGECTR_CONFIG_TEMPLATE
    ${PROJECT_SOURCE_DIR}/third_party/HugeCTR/HugeCTR/include/config.hpp.in
)

if(ENABLE_CUDA AND CMAKE_CUDA_COMPILER AND
   RECSTORE_HUGECTR_CUDA_HEADERS_AVAILABLE AND
   EXISTS ${HUGECTR_TENSOR2_HEADER} AND
   EXISTS ${HUGECTR_CONFIG_TEMPLATE})
    set(HUGECTR_TEST_GENERATED_INCLUDE_DIR
        ${PROJECT_BINARY_DIR}/third_party/HugeCTR/HugeCTR/include
    )
    file(MAKE_DIRECTORY ${HUGECTR_TEST_GENERATED_INCLUDE_DIR})
    configure_file(
        ${PROJECT_SOURCE_DIR}/third_party/HugeCTR/HugeCTR/include/config.hpp.in
        ${HUGECTR_TEST_GENERATED_INCLUDE_DIR}/config.hpp
        @ONLY
    )

    add_executable(test_hugectr_emb
        test_hugectr_emb.cpp
        ${PROJECT_SOURCE_DIR}/src/framework/hugectr/op_hugectr.cc
        ${PROJECT_SOURCE_DIR}/src/framework/hugectr/hierkv_backend.cc
        ${PROJECT_SOURCE_DIR}/src/framework/op.cc
        ${PROJECT_SOURCE_DIR}/src/framework/common/local_shm_kv_client_op.cc
        ${PROJECT_SOURCE_DIR}/src/framework/common/hierkv_local_runtime.cc
        ${PROJECT_SOURCE_DIR}/src/framework/common/local_shm_op_component.cc
        ${PROJECT_SOURCE_DIR}/src/framework/common/op_runtime_support.cc
        ${PROJECT_SOURCE_DIR}/src/framework/common/ps_client_config_adapter.cc
        ${PROJECT_SOURCE_DIR}/src/ps/client_factory.cc
        ${PROJECT_SOURCE_DIR}/src/ps/rdma/rdma_ps_client_adapter.cc
    )
    target_include_directories(test_hugectr_emb PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/src/ps/grpc
        ${PROJECT_SOURCE_DIR}/third_party/HugeCTR/HugeCTR
        ${PROJECT_SOURCE_DIR}/third_party/HugeCTR/HugeCTR/include
        ${HUGECTR_TEST_GENERATED_INCLUDE_DIR}
        ${RECSTORE_CUDA_INCLUDE_DIRS}
    )
    target_link_libraries(test_hugectr_emb PUBLIC
        base
        wq_ps_client
        grpc_ps_client
        dist_grpc_ps_client
        brpc_ps_client
        dist_brpc_ps_client
        local_shm_ps_client
        Folly::folly
        protobuf::libprotobuf
        gRPC::grpc++
        glog::glog
        ${CUDA_CUDART_LIBRARY}
    )
    target_link_options(test_hugectr_emb PUBLIC -Wl,--no-as-needed)
    add_test(NAME test_hugectr_emb COMMAND test_hugectr_emb)
    set_tests_properties(test_hugectr_emb PROPERTIES LABELS "hierkv;hugectr")
else()
    message(STATUS
        "Skipping HugeCTR runtime tests: CUDA or HugeCTR headers/templates are unavailable."
    )
endif()

add_executable(brpc_ps_server_unit_test
    test_brpc_ps_server.cpp
    ${PROJECT_SOURCE_DIR}/src/ps/brpc/brpc_ps_server.cpp
)
target_include_directories(brpc_ps_server_unit_test PUBLIC ${BRPC_INCLUDE_PATH})
target_include_directories(brpc_ps_server_unit_test PRIVATE
    ${PROJECT_SOURCE_DIR}/src/ps/brpc
)
target_compile_definitions(brpc_ps_server_unit_test PRIVATE RECSTORE_NO_SERVER_MAIN)
target_link_libraries(brpc_ps_server_unit_test PUBLIC
    base
    ps_base
    ps_proto
    ${BRPC_LIB}
    ${CUSTOM_PROTOBUF_LIB}
    ${SYSTEM_OPENSSL_SSL_LIB}
    ${SYSTEM_OPENSSL_CRYPTO_LIB}
    ZLIB::ZLIB
    Threads::Threads
    dl
    stdc++fs
    kv_engine
    sparse_tensor
    gflags
    leveldb
    TBB::tbb
    gtest
    gtest_main
)
add_test(NAME brpc_ps_server_unit_test COMMAND brpc_ps_server_unit_test)
set_tests_properties(brpc_ps_server_unit_test PROPERTIES LABELS "ps_unit")

add_executable(test_ps_batch_put
    test_ps_batch_put.cpp
    ${PROJECT_SOURCE_DIR}/src/ps/brpc/brpc_ps_server.cpp
)
target_include_directories(test_ps_batch_put PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/ps/brpc
    ${BRPC_INCLUDE_PATH}
)
target_compile_definitions(test_ps_batch_put PRIVATE RECSTORE_NO_SERVER_MAIN)
target_link_libraries(test_ps_batch_put PUBLIC
    base
    ps_base
    ps_proto
    ${BRPC_LIB}
    ${CUSTOM_PROTOBUF_LIB}
    ${SYSTEM_OPENSSL_SSL_LIB}
    ${SYSTEM_OPENSSL_CRYPTO_LIB}
    ZLIB::ZLIB
    Threads::Threads
    dl
    stdc++fs
    kv_engine
    sparse_tensor
    gflags
    leveldb
    TBB::tbb
    gtest
    gtest_main
)
add_test(NAME test_ps_batch_put COMMAND test_ps_batch_put)
set_tests_properties(test_ps_batch_put PROPERTIES LABELS "ps_unit")

add_executable(test_rdma_rc_protocol test_rdma_rc_protocol.cpp)
target_sources(test_rdma_rc_protocol PRIVATE
    ${PROJECT_SOURCE_DIR}/src/ps/base/parameters.cpp
)
target_link_libraries(test_rdma_rc_protocol PUBLIC
    base
    ps_common
    gtest
    gtest_main
    pthread
)
add_test(NAME test_rdma_rc_protocol COMMAND test_rdma_rc_protocol)

add_executable(test_rdma_control_plane
    test_rdma_control_plane.cpp
    ${PROJECT_SOURCE_DIR}/src/ps/rdma/control_plane.cc
)
target_link_libraries(test_rdma_control_plane PUBLIC
    base
    ps_proto
    gRPC::grpc++
    gtest
    gtest_main
    pthread
)
add_test(NAME test_rdma_control_plane COMMAND test_rdma_control_plane)

# The fault-injection driver can only run on a host with RDMA hardware; its
# scenario table is checked against the integration test source here instead.
add_python_unittest(
    petps_fault_injection_driver_py
    src/test/scripts/test_run_petps_fault_injection.py
)
set_tests_properties(
    petps_fault_injection_driver_py
    PROPERTIES
    LABELS "python"
)

add_executable(test_ps_transport_benchmark test_ps_transport_benchmark.cpp)
target_link_libraries(test_ps_transport_benchmark PUBLIC
    base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_ps_transport_benchmark COMMAND test_ps_transport_benchmark)

# Performance smoke cases (label perf_smoke).
#
# Canaries, not gates: they run the real benchmark binaries at tiny scale and
# assert that the expected metric lines parse. They never compare numbers, so
# they are safe on shared CI runners without RDMA. Cases labelled `perf` need
# owned hardware and are excluded from CI (`-LE "^perf$"`).
foreach(_perf_smoke_case
        kvengine_c_read
        kvengine_a_mixed
        ps_local_shm_fetch)
    add_test(
        NAME perf_smoke_${_perf_smoke_case}
        COMMAND ${Python3_EXECUTABLE}
                ${PROJECT_SOURCE_DIR}/tools/benchmarks/perf_suite.py
                run
                --case ${_perf_smoke_case}
                --repeats 1
                --build-dir ${CMAKE_BINARY_DIR}
                --output-dir ${CMAKE_CURRENT_BINARY_DIR}/perf/${_perf_smoke_case}
    )
    set_tests_properties(
        perf_smoke_${_perf_smoke_case}
        PROPERTIES
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        LABELS "perf_smoke"
        RESOURCE_LOCK perf_smoke
        TIMEOUT 120
        ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
    )
endforeach()

# Logic-level unit tests for the perf driver (no benchmark binaries required).
add_python_unittest(
    perf_suite_unit_py
    tools.benchmarks.perf.test_perf_suite
)
set_tests_properties(perf_suite_unit_py PROPERTIES LABELS "python")

add_executable(test_raw_verbs_allocator test_raw_verbs_allocator.cpp)
target_link_libraries(test_raw_verbs_allocator PUBLIC
    base
    gtest
    gtest_main
    pthread
)
add_test(NAME test_raw_verbs_allocator COMMAND test_raw_verbs_allocator)
add_executable(test_storage_cache_lru test_storage_cache_lru.cpp)
target_link_libraries(test_storage_cache_lru PUBLIC
    gtest
    gtest_main
    pthread
    storage_cache_lru
)
add_test(NAME test_storage_cache_lru COMMAND test_storage_cache_lru)

# report 单元测试
if(USE_PERF_REPORT)
    add_executable(test_report test_report.cpp)
    target_link_libraries(test_report PUBLIC
        report_client
        gtest
        gtest_main
        pthread
    )
    add_test(NAME test_report COMMAND test_report)
endif()
