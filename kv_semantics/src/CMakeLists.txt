if(BUILD_MOONCAKE_PLUGIN)
    # find_path skips the prefix search when its cache entry is empty.
    if(MOONCAKE_PLUGIN_INCLUDE_DIR STREQUAL "")
        unset(MOONCAKE_PLUGIN_INCLUDE_DIR CACHE)
    endif()
    find_path(MOONCAKE_PLUGIN_INCLUDE_DIR
        NAMES external_store_plugin.h
        PATH_SUFFIXES mooncake_store
        DOC "Directory containing Mooncake's external_store_plugin.h")
    if(NOT EXISTS "${MOONCAKE_PLUGIN_INCLUDE_DIR}/external_store_plugin.h")
        message(FATAL_ERROR
            "The Mooncake plugin requires external_store_plugin.h. "
            "Set MOONCAKE_PLUGIN_INCLUDE_DIR to its directory or set BUILD_MOONCAKE_PLUGIN=OFF.")
    endif()

    add_library(kvclient_mooncake_plugin SHARED mooncake/kvclient_plugin.cc)
    target_include_directories(kvclient_mooncake_plugin PRIVATE "${MOONCAKE_PLUGIN_INCLUDE_DIR}")
    target_link_libraries(kvclient_mooncake_plugin PRIVATE kv_client)
    set_target_properties(kvclient_mooncake_plugin PROPERTIES INSTALL_RPATH "$ORIGIN")
    install(TARGETS kvclient_mooncake_plugin
            LIBRARY DESTINATION "${KV_CLIENT_INSTALL_LIBDIR}" COMPONENT ucm)
    install(FILES ../kv_test/mooncake.env.example
            DESTINATION "${KV_CLIENT_INSTALL_LIBDIR}" COMPONENT ucm)
endif()
