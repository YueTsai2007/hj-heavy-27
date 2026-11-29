cmake_minimum_required(VERSION 3.8)
project(heavy_v4_sim LANGUAGES NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch meshes models urdf worlds
  DESTINATION share/${PROJECT_NAME}
)
install(FILES README.md DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/swerve_drive DESTINATION lib/${PROJECT_NAME})

ament_package()
