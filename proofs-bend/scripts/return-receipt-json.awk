# Convert a return-search receipt to JSON Lines without changing the Bend evaluator.
BEGIN {
    destination = ENVIRON["RETURN_JSON_RECEIPT"]
    for (i = 1; i < 32; i++) escapes[sprintf("%c", i)] = sprintf("\\u%04x", i)
    escapes["\\"] = "\\\\"
    escapes["\""] = "\\\""
}

function quote(str,    result, i, ch) {
    result = "\""
    for (i = 1; i <= length(str); i++) {
        ch = substr(str, i, 1)
        result = result (ch in escapes ? escapes[ch] : ch)
    }
    return result "\""
}

function value(str) {
    if (str == "none") return "null"
    if (str ~ /^[0-9]+$/) {
        sub(/^0+/, "", str)
        return length(str) ? str : "0"
    }
    return quote(str)
}

function fields(start,    result, i, sep, key) {
    result = ""
    for (i = start; i <= NF; i++) {
        sep = index($i, "=")
        if (!sep) continue
        key = substr($i, 1, sep - 1)
        if (key ~ /^[a-zA-Z_][a-zA-Z_0-9]*$/)
            result = result "," quote(key) ":" value(substr($i, sep + 1))
    }
    return result
}

function bins(start,    result, i, part, delim) {
    result = ",\"bins\":["
    delim = ""
    for (i = start; i <= NF; i++) {
        if ($i !~ /^[0-9]+\/[0-9]+\/[a-z_]+=[0-9]+$/) continue
        split($i, part, "[/=]")
        result = result delim "{\"completed_bags\":" value(part[1]) ",\"pieces_remaining\":" value(part[2]) \
            ",\"reason\":" quote(part[3]) ",\"count\":" value(part[4]) "}"
        delim = ","
    }
    return result "]"
}

function emit(event, attributes,    context, line) {
    context = attempt == "" ? "" : ",\"attempt_fuel\":" value(attempt)
    line = "{\"event\":" quote(event) context attributes "}"
    if (destination != "") {
        print line >> destination
        fflush(destination)
    }
    print line
    fflush()
}

/^receipt=/ { emit("receipt", ",\"path\":" quote(substr($0, 9))); next }
/^json_receipt=/ { emit("json_receipt", ",\"path\":" quote(substr($0, 14))); next }
/^revision=/ { emit("run", ",\"schema_version\":1" fields(1)); next }
/^attempt / {
    attempt = substr($2, 6)
    emit("attempt_start", fields(2))
    next
}
/^diag_hist / { emit($1, fields(2) bins(2)); next }
/^diag_[a-z_]+ / { emit($1, fields(2)); next }
/^progress / { emit("progress", fields(2)); next }
/^running / { emit("resources", fields(2)); next }
/^exit=/ { emit("attempt_exit", fields(1)); next }
/^(FINISHED|WALL_LIMIT|RSS_LIMIT)( |$)/ {
    emit("attempt_stop", ",\"reason\":" quote(tolower($1)) fields(2))
    next
}
/^UNKNOWN: / { emit("result", ",\"status\":\"UNKNOWN\",\"message\":" quote(substr($0, 10))); next }
/^CHECKED_RETURN_CANDIDATE / {
    emit("result", ",\"status\":\"CHECKED_RETURN_CANDIDATE\"" fields(2))
    next
}
NF { emit("message", ",\"message\":" quote($0)) }
