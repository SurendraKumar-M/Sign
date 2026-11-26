Pod::Spec.new do |s|
  s.name           = 'SignBridgeHandLandmarker'
  s.version        = '1.0.0'
  s.summary        = 'On-device hand landmark detection for SignBridge'
  s.description    = 'Native MediaPipe hand landmark detection for Expo.'
  s.license        = { :type => 'MIT' }
  s.author         = 'SignBridge'
  s.homepage       = 'https://expo.dev'
  s.source         = { :git => 'https://github.com/expo/expo.git' }
  s.platforms      = { :ios => '15.0' }
  s.swift_version  = '5.9'
  s.static_framework = true
  s.source_files   = '**/*.{h,m,mm,swift}'
  s.resources      = '../assets/hand_landmarker.task'

  s.dependency 'ExpoModulesCore'
  s.dependency 'MediaPipeTasksVision', '0.10.35'
end
