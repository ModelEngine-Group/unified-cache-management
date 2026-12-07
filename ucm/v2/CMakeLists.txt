add_library(ucm_v2_include INTERFACE)
target_include_directories(ucm_v2_include INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/transfer
    ${CMAKE_CURRENT_SOURCE_DIR}/store
    ${CMAKE_CURRENT_SOURCE_DIR}/proxy
)

set(CMAKE_INSTALL_RPATH "$ORIGIN")

add_subdirectory(transfer)
add_subdirectory(store)
add_subdirectory(proxy)
if(BUILD_UNIT_TESTS)
    add_subdirectory(test)
endif()
