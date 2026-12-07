add_library(ucm_v2_include INTERFACE)
target_include_directories(ucm_v2_include INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/transfer
)

set(CMAKE_INSTALL_RPATH "$ORIGIN")

add_subdirectory(transfer)
if(BUILD_UNIT_TESTS)
    add_subdirectory(test)
endif()
