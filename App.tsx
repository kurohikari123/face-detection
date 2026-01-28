import React, { useState, useEffect, useRef } from 'react';
import { View, Text, StyleSheet, Alert, TouchableOpacity, ActivityIndicator } from 'react-native';
import { Camera, useCameraDevice, useFrameProcessor } from 'react-native-vision-camera';
import { useFaceDetector } from 'react-native-vision-camera-face-detector';
import { useTensorflowModel } from 'react-native-fast-tflite';
import ImageResizer from '@bam.tech/react-native-image-resizer';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { runOnJS } from 'react-native-worklets-core';
import RNFS from 'react-native-fs';
import { Buffer } from 'buffer';

export default function App() {
  const device = useCameraDevice('front');
  const [hasPermission, setHasPermission] = useState(false);
  const [faceDetected, setFaceDetected] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);

  // 1. Load Model
  // Ensure 'mobile_face_net.tflite' is in android/app/src/main/assets/
  const objectDetection = useTensorflowModel(require('./assets/facenet.tflite'));
  const model = objectDetection.state === 'loaded' ? objectDetection.model : undefined;

  useEffect(() => {
    (async () => {
      const status = await Camera.requestCameraPermission();
      setHasPermission(status === 'granted');
    })();
  }, []);

  // 2. Face Detector (UI Feedback)
  const { detectFaces } = useFaceDetector({ performanceMode: 'fast' });

  const frameProcessor = useFrameProcessor((frame) => {
    'worklet';
    const faces = detectFaces(frame);
    if (faces.length > 0) {runOnJS(setFaceDetected)(true);}
    else {runOnJS(setFaceDetected)(false);}
  }, []);

  // --- HELPER: CONVERT IMAGE TO FLOAT32 ARRAY ---
  // MobileFaceNet needs: 112x112x3, Values -1.0 to 1.0
  const imageToInputData = async (uri) => {
    const base64 = await RNFS.readFile(uri, 'base64');
    const buffer = Buffer.from(base64, 'base64');

    // Note: In a real production CLI app, doing this loop in JS is slow.
    // Ideally, you write a small Native Module (Java/C++) to do this conversion.
    // For this prototype, we do it in JS.
    const floatArray = new Float32Array(112 * 112 * 3);

    // This is a naive decoding (assuming generic RGB extraction)
    // Since we don't have a fast native decoder here, we treat bytes as raw.
    // *Warning*: This JS loop will be the slowest part (approx 500ms).
    for (let i = 0; i < floatArray.length; i++) {
        // Normalize 0-255 -> -1.0 to 1.0
        floatArray[i] = (buffer[i] - 127.5) / 128.0;
    }
    return floatArray;
  };

  // --- HELPER: MATH LOGIC ---
  const calculateConfidence = (vectorA, vectorB) => {
    if (!vectorA || !vectorB) {return 0;}

    // 1. Euclidean Distance
    let sum = 0;
    for (let i = 0; i < vectorA.length; i++) {
      const diff = vectorA[i] - vectorB[i];
      sum += diff * diff;
    }
    const distance = Math.sqrt(sum);

    // 2. Convert to Confidence %
    // MobileFaceNet Threshold: usually 1.0 or 1.1 implies "Different Person"
    const threshold = 1.0;

    if (distance > threshold) {return { match: false, score: 0 };}

    // Invert: 0 distance = 100% score
    const score = ((threshold - distance) / threshold) * 100;
    return { match: true, score: score.toFixed(1) };
  };

  // 3. MAIN AUTH LOGIC
  const handleAuth = async (mode) => {
    if (!camera.current || isProcessing || !model) {return;}
    setIsProcessing(true);

    try {
      // A. Capture
      const photo = await camera.current.takePhoto({
        qualityPrioritization: 'speed',
        enableShutterSound: false,
      });

      // B. Resize (112x112)
      const resized = await ImageResizer.createResizedImage(
        `file://${photo.path}`, 112, 112, 'JPEG', 100, 0, null, false,
        { mode: 'cover', onlyScaleDown: false }
      );

      // C. Prepare Input
      const inputData = await imageToInputData(resized.uri);

      // D. Run Model
      // fast-tflite runSync returns the output tensor (Float32Array)
      const output = model.runSync([inputData]);
      const currentVector = output[0]; // The embedding (192 float array)

      // E. Logic
      if (mode === 'REGISTER') {
        await AsyncStorage.setItem('userFace', JSON.stringify(Object.values(currentVector)));
        Alert.alert('Success', 'Face Registered!');
      }
      else {
        const savedStr = await AsyncStorage.getItem('userFace');
        if (!savedStr) {
            Alert.alert('Error', 'No user registered');
            setIsProcessing(false);
            return;
        }

        const savedVector = JSON.parse(savedStr);

        // COMPARE
        const result = calculateConfidence(savedVector, currentVector);

        if (result.match) {
            Alert.alert('Access Granted', `Confidence: ${result.score}%`);
        } else {
            Alert.alert('Access Denied', 'Face Not Recognized (Confidence: 0%)');
        }
      }

    } catch (e) {
      console.error(e);
      Alert.alert('Error', 'Processing failed');
    } finally {
      setIsProcessing(false);
    }
  };

  const camera = useRef(null);
  if (!device || !hasPermission) {return <ActivityIndicator />;}

  return (
    <View style={styles.container}>
      <View style={[styles.circle, { borderColor: faceDetected ? 'lime' : 'white' }]}>
        <Camera
          ref={camera}
          style={StyleSheet.absoluteFill}
          device={device}
          isActive={true}
          frameProcessor={frameProcessor}
          pixelFormat="yuv"
          photo={true}
        />
      </View>
      <Text style={styles.text}>{isProcessing ? 'Analyzing...' : (faceDetected ? 'Face Locked' : 'Align Face')}</Text>

      <View style={styles.controls}>
        <TouchableOpacity style={styles.btn} onPress={() => handleAuth('REGISTER')}>
            <Text style={{color:'black', fontWeight:'bold'}}>Register</Text>
        </TouchableOpacity>
        <TouchableOpacity style={styles.btn} onPress={() => handleAuth('LOGIN')}>
            <Text style={{color:'black', fontWeight:'bold'}}>Login</Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: 'black', alignItems: 'center', justifyContent: 'center' },
  circle: { width: 300, height: 300, borderRadius: 150, overflow: 'hidden', borderWidth: 4, marginBottom: 20 },
  text: { color: 'white', fontSize: 20, marginBottom: 20 },
  controls: { flexDirection: 'row', gap: 20 },
  btn: { backgroundColor: 'white', paddingVertical: 15, paddingHorizontal: 30, borderRadius: 10 },
});
