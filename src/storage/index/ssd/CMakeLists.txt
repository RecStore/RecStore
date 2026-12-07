add_library(cceh CCEH.cpp)

set_target_properties(cceh PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(cceh
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(cceh
  PUBLIC
    base
    glog
    io_backend
)
