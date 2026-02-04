cmake_minimum_required(VERSION 3.15)
project(openspiel_pimc_bot LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED OPEN_SPIEL_DIR)
  message(FATAL_ERROR "OPEN_SPIEL_DIR is required (path to OpenSpiel source).")
endif()

get_filename_component(OPEN_SPIEL_PARENT "${OPEN_SPIEL_DIR}" DIRECTORY)
set(OPEN_SPIEL_INCLUDE "${OPEN_SPIEL_PARENT}")
set(OPEN_SPIEL_BUILD "${OPEN_SPIEL_DIR}/build")

find_package(Torch REQUIRED)

include_directories(${OPEN_SPIEL_INCLUDE})
include_directories(${OPEN_SPIEL_BUILD})
include_directories(${OPEN_SPIEL_DIR}/abseil-cpp)
include_directories(${OPEN_SPIEL_DIR}/json/include)

link_directories(${OPEN_SPIEL_BUILD})

add_executable(openspiel_pimc_bot main.cpp meld_hunter.cpp)
target_link_libraries(openspiel_pimc_bot PRIVATE open_spiel ${TORCH_LIBRARIES})

set_property(TARGET openspiel_pimc_bot PROPERTY CXX_STANDARD 17)
