// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
#pragma once

#undef LOG_EMERG
#undef LOG_ALERT
#undef LOG_CRIT
#undef LOG_ERR
#undef LOG_WARN
#undef LOG_NOTICE
#undef LOG_INFO
#undef LOG_VERBOSE
#undef LOG_V1
#undef LOG_V2
#undef LOG_V3
#undef LOG_V4
#undef LOG_V5
#undef LOG_DEBUG
#undef LOG_DEBUG_ERR
#undef LOG_DEBUG_WARN

#define LOG_EMERG(x, ...) ((void)0)
#define LOG_ALERT(x, ...) ((void)0)
#define LOG_CRIT(x, ...) ((void)0)
#define LOG_ERR(x, ...) ((void)0)
#define LOG_WARN(x, ...) ((void)0)
#define LOG_NOTICE(x, ...) ((void)0)
#define LOG_INFO(x, ...) ((void)0)
#define LOG_VERBOSE(x, ...) ((void)0)
#define LOG_V1(x, ...) ((void)0)
#define LOG_V2(x, ...) ((void)0)
#define LOG_V3(x, ...) ((void)0)
#define LOG_V4(x, ...) ((void)0)
#define LOG_V5(x, ...) ((void)0)
#define LOG_DEBUG(x, ...) ((void)0)
#define LOG_DEBUG_ERR(x, ...) ((void)0)
#define LOG_DEBUG_WARN(x, ...) ((void)0)

#define WHITE_BOLD_S ""
#define RED(x) x
#define RED_BOLD(x) x
#define YELLOW(x) x
#define YELLOW_BOLD(x) x
#define YELLOW_BG_BOLD(x) x
