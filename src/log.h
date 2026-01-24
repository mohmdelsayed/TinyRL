/**
 * @file log.h
 * @brief Lightweight logging for host and embedded targets.
 * 
 * Provides unified logging that works on desktop and embedded (ESP32).
 * Define AG_LOG_DISABLE to completely remove logging overhead.
 * 
 * @example
 *   AG_LOG("Loss: %f step=%d", loss, step);
 */

#pragma once

#include <cstdio>
#include <cstdarg>

#ifndef AG_LOG_BUFFER_SIZE
#define AG_LOG_BUFFER_SIZE 256
#endif

#ifdef AG_LOG_DISABLE
  #define AG_LOG(...) ((void)0)
#elif defined(AG_EMBEDDED)
  #define AG_LOG(...) do { std::printf(__VA_ARGS__); std::printf("\n"); } while(0)
#else
  #include <iostream>
  namespace ag { namespace detail {
      inline void log_impl(const char* fmt, ...) {
          char buf[AG_LOG_BUFFER_SIZE];
          std::va_list args;
          va_start(args, fmt);
          std::vsnprintf(buf, sizeof(buf), fmt, args);
          va_end(args);
          std::cout << buf << '\n';
      }
  }}
  #define AG_LOG(...) ag::detail::log_impl(__VA_ARGS__)
#endif
