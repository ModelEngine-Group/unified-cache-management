/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#include <cstdint>
#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "proxy_assembler.h"
#include "proxy_interface.h"
#include "status/status.h"
#include "type/block.h"

namespace py = pybind11;

namespace UC::Proxy {

namespace {

class UcmError : public std::runtime_error {
public:
    explicit UcmError(const Status& status)
        : std::runtime_error(status.ToString()), code_{status.Underlying()}
    {
    }

    int32_t Code() const noexcept { return code_; }

private:
    int32_t code_;
};

py::object ErrorCodeAttr(const py::handle& errorCodeType, std::int32_t code)
{
    for (const auto& entry : Status::kErrorEntries) {
        if (static_cast<std::int32_t>(entry.code) == code) {
            return errorCodeType.attr(entry.name);
        }
    }
    return py::int_(code);  // unreachable: every Status code has a table row
}

/* The two class objects the translator below needs, parked here at
 * module init: pybind11's translators are plain function pointers,
 * so the translator cannot capture. Raw pointers on purpose -- the
 * objects live in the module's namespace for as long as the module
 * does, and plain pointers keep the static(s) free of reference
 * counting. */
PyObject* g_ucmErrorType = nullptr;
PyObject* g_errorCodeType = nullptr;

/* Raises a UcmError instance carrying its status code as the `code`
 * attribute. Message and args stay the status text, so string-based
 * handling is unchanged. */
void TranslateUcmError(std::exception_ptr p)
{
    try {
        if (p) { std::rethrow_exception(p); }
    } catch (const UcmError& e) {
        py::object type = py::reinterpret_borrow<py::object>(g_ucmErrorType);
        py::object value = type(py::str(e.what()));
        value.attr("code") = ErrorCodeAttr(g_errorCodeType, e.Code());
        py::set_error(type, value);
    }
}

std::vector<bool> ToBoolVector(const py::sequence& sequence, const std::string& key)
{
    std::vector<bool> values;
    values.reserve(sequence.size());
    for (auto element : sequence) {
        if (!py::isinstance<py::bool_>(element)) {
            throw py::type_error("expected bool elements for key '" + key + "'");
        }
        values.push_back(element.cast<bool>());
    }
    return values;
}

std::vector<std::int64_t> ToInt64Vector(const py::sequence& sequence, const std::string& key)
{
    std::vector<std::int64_t> values;
    values.reserve(sequence.size());
    for (auto element : sequence) {
        if (!py::isinstance<py::int_>(element) || py::isinstance<py::bool_>(element)) {
            throw py::type_error("expected int elements for key '" + key + "'");
        }
        values.push_back(element.cast<std::int64_t>());
    }
    return values;
}

std::vector<double> ToDoubleVector(const py::sequence& sequence, const std::string& key)
{
    std::vector<double> values;
    values.reserve(sequence.size());
    for (auto element : sequence) {
        if (!py::isinstance<py::float_>(element)) {
            throw py::type_error("expected float elements for key '" + key + "'");
        }
        values.push_back(element.cast<double>());
    }
    return values;
}

std::vector<std::string> ToStringVector(const py::sequence& sequence, const std::string& key)
{
    std::vector<std::string> values;
    values.reserve(sequence.size());
    for (auto element : sequence) {
        if (!py::isinstance<py::str>(element)) {
            throw py::type_error("expected str elements for key '" + key + "'");
        }
        values.push_back(element.cast<std::string>());
    }
    return values;
}

Dict ToDict(const py::dict& source)
{
    Dict target;
    for (auto item : source) {
        if (!py::isinstance<py::str>(item.first)) {
            throw py::type_error("configuration keys must be str");
        }
        const std::string key = item.first.cast<std::string>();
        const py::handle value = item.second;
        if (py::isinstance<py::dict>(value)) {
            target.Set(key, ToDict(py::reinterpret_borrow<py::dict>(value)));
        } else if (py::isinstance<py::str>(value)) {
            target.Set(key, value.cast<std::string>());
        } else if (py::isinstance<py::bool_>(value)) {
            target.Set(key, value.cast<bool>());
        } else if (py::isinstance<py::int_>(value)) {
            target.Set(key, value.cast<std::int64_t>());
        } else if (py::isinstance<py::float_>(value)) {
            target.Set(key, value.cast<double>());
        } else if (py::isinstance<py::bytes>(value)) {
            throw py::type_error("unsupported value type for key '" + key + "'");
        } else if (py::isinstance<py::sequence>(value)) {
            auto sequence = py::reinterpret_borrow<py::sequence>(value);
            if (sequence.empty()) {
                throw py::type_error("unsupported empty sequence for key '" + key + "'");
            } else if (py::isinstance<py::bool_>(sequence[0])) {
                target.Set(key, ToBoolVector(sequence, key));
            } else if (py::isinstance<py::int_>(sequence[0])) {
                target.Set(key, ToInt64Vector(sequence, key));
            } else if (py::isinstance<py::float_>(sequence[0])) {
                target.Set(key, ToDoubleVector(sequence, key));
            } else if (py::isinstance<py::str>(sequence[0])) {
                target.Set(key, ToStringVector(sequence, key));
            } else {
                throw py::type_error("unsupported element type for key '" + key + "'");
            }
        } else {
            throw py::type_error("unsupported value type for key '" + key + "'");
        }
    }
    return target;
}

/* Releases the GIL around one C++ call: the Python-side argument and
 * result conversions stay under the GIL, the call itself -- which may
 * write the shared metadata channels or wait on the layers below --
 * does not. A C++ exception unwinds through this scope, so the GIL is
 * back before pybind turns it into a Python error. */
template <typename Call>
decltype(auto) WithoutGil(Call&& call)
{
    py::gil_scoped_release release;
    return std::forward<Call>(call)();
}

class BlobView {
public:
    BlobView(const py::handle& values, const char* what)
    {
        if (::PyObject_GetBuffer(values.ptr(), &buffer_, PyBUF_SIMPLE) != 0) {
            throw py::type_error(std::string(what) +
                                 " must be bytes or a C-contiguous numpy array" + FailureReason());
        }
    }
    ~BlobView() { ::PyBuffer_Release(&buffer_); }
    BlobView(const BlobView&) = delete;
    BlobView& operator=(const BlobView&) = delete;

    const char* data() const { return static_cast<const char*>(buffer_.buf); }
    std::size_t size() const { return static_cast<std::size_t>(buffer_.len); }

private:
    static std::string FailureReason()
    {
        PyObject* type = nullptr;
        PyObject* value = nullptr;
        PyObject* trace = nullptr;
        ::PyErr_Fetch(&type, &value, &trace);
        std::string reason;
        if (value != nullptr) {
            if (PyObject* text = ::PyObject_Str(value)) {
                if (const char* utf8 = ::PyUnicode_AsUTF8(text)) { reason = utf8; }
                ::Py_DECREF(text);
            }
        }
        ::Py_XDECREF(type);
        ::Py_XDECREF(value);
        ::Py_XDECREF(trace);
        return reason.empty() ? reason : ": " + reason;
    }

    Py_buffer buffer_{};
};

std::vector<BlockId> ToBlockIdVector(const py::handle& ids)
{
    static_assert(sizeof(BlockId) == 16, "the packed fast path copies raw 16-byte blocks");

    const BlobView data(ids, "block ids");
    if (data.size() % sizeof(BlockId) != 0) {
        throw py::value_error("packed block ids: length must be a multiple of 16 bytes");
    }
    std::vector<BlockId> blockIds(data.size() / sizeof(BlockId));
    std::memcpy(blockIds.data(), data.data(), data.size());
    return blockIds;
}

/* The accepted keys answer as one packed blob; empty means nothing to do. */
py::bytes ToBlockIdBytes(const std::vector<BlockId>& ids)
{
    static_assert(sizeof(BlockId) == 16, "the packed fast path copies raw 16-byte blocks");
    return py::bytes(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(BlockId));
}

/* Builds one JobDescriptor from the packed calling form: a block-id
 * blob plus three flat uint64 blobs (pointers, sizes, offsets) holding
 * the same number of values, a whole number of rows per block. The row
 * length follows from the blob lengths -- nothing is passed in -- and
 * each row is copied straight out of its blob: no intermediate flat
 * arrays. */
JobDescriptor PackedJob(const py::handle& blockIds, const py::handle& pointers,
                        const py::handle& sizes, const py::handle& offsets, std::string description,
                        std::uintptr_t prerequisiteHandle)
{
    static_assert(sizeof(void*) == sizeof(std::uint64_t), "pointer rows copy as 8-byte words");
    static_assert(sizeof(std::size_t) == sizeof(std::uint64_t), "size rows copy as 8-byte words");

    std::vector<BlockId> ids = ToBlockIdVector(blockIds);
    const std::size_t n = ids.size();

    const BlobView pointerData(pointers, "pointers");
    const BlobView sizeData(sizes, "sizes");
    const BlobView offsetData(offsets, "offsets");
    if (pointerData.size() % sizeof(std::uint64_t) != 0 ||
        sizeData.size() % sizeof(std::uint64_t) != 0 ||
        offsetData.size() % sizeof(std::uint64_t) != 0) {
        throw py::value_error(
            "packed job: pointers, sizes, and offsets must each hold a multiple of 8 bytes");
    }
    if (sizeData.size() != pointerData.size() || offsetData.size() != pointerData.size()) {
        throw py::value_error(
            "packed job: pointers, sizes, and offsets must hold the same number of uint64 values");
    }
    const std::size_t words = pointerData.size() / sizeof(std::uint64_t);

    std::size_t rows = 0;
    if (n == 0) {
        if (words != 0) {
            throw py::value_error("packed job: an empty job takes empty payload blobs");
        }
    } else {
        if (words % n != 0) {
            throw py::value_error(
                "packed job: pointers, sizes, and offsets must hold a whole number of rows per "
                "block");
        }
        rows = words / n;
        if (rows == 0) {
            throw py::value_error("packed job: every block needs at least one pointer");
        }
    }

    JobDescriptor job;
    job.blockIds = std::move(ids);
    job.description = std::move(description);
    job.prerequisiteHandle = prerequisiteHandle;
    job.payloads.reserve(n);
    const std::size_t rowBytes = rows * sizeof(std::uint64_t);
    for (std::size_t i = 0; i < n; ++i) {
        BlockPayload payload;
        payload.pointers.resize(rows);
        std::memcpy(payload.pointers.data(), pointerData.data() + i * rowBytes, rowBytes);
        payload.sizes.resize(rows);
        std::memcpy(payload.sizes.data(), sizeData.data() + i * rowBytes, rowBytes);
        payload.offsets.resize(rows);
        std::memcpy(payload.offsets.data(), offsetData.data() + i * rowBytes, rowBytes);
        job.payloads.push_back(std::move(payload));
    }
    return job;
}

}  // namespace

}  // namespace UC::Proxy

PYBIND11_MODULE(ucm_proxy, m)
{
    using namespace UC;
    using namespace UC::Proxy;

    py::exception<UcmError> ucmError(m, "UcmError", PyExc_RuntimeError);
    g_ucmErrorType = ucmError.ptr();

    /* The table in Status as Python enum members: the values callers branch on. */
    py::enum_<Status::Error> errorCode(m, "ErrorCode", "status error codes carried by UcmError");
    for (const auto& entry : Status::kErrorEntries) { errorCode.value(entry.name, entry.code); }
    g_errorCodeType = errorCode.ptr();

    /* Registered after the two classes above, so it runs first --
     * pybind11 tries translators most-recent-first: TranslateUcmError
     * handles every UcmError, and the string-only translator that
     * py::exception registered never gets a turn. */
    py::register_exception_translator(&TranslateUcmError);

    py::class_<Scheduler>(m, "Scheduler")
        .def(
            "lookup",
            [](Scheduler& self, const py::object& blockIds) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                const auto result = WithoutGil([&] { return self.Lookup(ids); });
                /* The hit array as one bytes object: no per-element
                 * Python integers on the hot path. */
                return std::make_pair(py::bytes(reinterpret_cast<const char*>(result.first.data()),
                                                result.first.size()),
                                      result.second);
            },
            py::arg("block_ids"))
        .def(
            "lookup_on_prefix",
            [](Scheduler& self, const py::object& blockIds) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                return WithoutGil([&] { return self.LookupOnPrefix(ids); });
            },
            py::arg("block_ids"))
        .def(
            "lookup_on_reverse",
            [](Scheduler& self, const py::object& blockIds) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                return WithoutGil([&] { return self.LookupOnReverse(ids); });
            },
            py::arg("block_ids"))
        .def(
            "touch",
            [](Scheduler& self, const py::object& blockIds) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                WithoutGil([&] { self.Touch(ids); });
            },
            py::arg("block_ids"))
        .def(
            "prepare_load",
            [](Scheduler& self, const py::object& blockIds) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                const Status st = WithoutGil([&] { return self.PrepareLoad(ids); });
                if (st.Failure()) { throw UcmError(st); }
            },
            py::arg("block_ids"))
        .def(
            "finish_load",
            [](Scheduler& self, const py::object& blockIds, bool success) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                WithoutGil([&] { self.FinishLoad(ids, success); });
            },
            py::arg("block_ids"), py::arg("success"))
        .def(
            "prepare_dump",
            [](Scheduler& self, const py::object& blockIds) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                auto result = WithoutGil([&] { return self.PrepareDump(ids); });
                if (!result) { throw UcmError(result.Error()); }
                return py::bytes(reinterpret_cast<const char*>(result.Value().data()),
                                 result.Value().size());
            },
            py::arg("block_ids"))
        .def(
            "finish_dump",
            [](Scheduler& self, const py::object& blockIds, bool success) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                WithoutGil([&] { self.FinishDump(ids, success); });
            },
            py::arg("block_ids"), py::arg("success"))
        .def(
            "prepare_prefetch",
            [](Scheduler& self, const py::object& blockIds) {
                const std::vector<BlockId> candidates = ToBlockIdVector(blockIds);
                auto result = WithoutGil([&] { return self.PreparePrefetch(candidates); });
                if (!result) { throw UcmError(result.Error()); }
                return ToBlockIdBytes(result.Value());
            },
            py::arg("block_ids"))
        .def(
            "finish_prefetch",
            [](Scheduler& self, const py::object& blockIds, bool success) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                WithoutGil([&] { self.FinishPrefetch(ids, success); });
            },
            py::arg("block_ids"), py::arg("success"))
        .def("prepare_offload",
             [](Scheduler& self) {
                 auto result = WithoutGil([&] { return self.PrepareOffload(); });
                 if (!result) { throw UcmError(result.Error()); }
                 return ToBlockIdBytes(result.Value());
             })
        .def(
            "finish_offload",
            [](Scheduler& self, const py::object& blockIds, bool success) {
                const std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                WithoutGil([&] { self.FinishOffload(ids, success); });
            },
            py::arg("block_ids"), py::arg("success"));

    py::class_<Worker>(m, "Worker")
        .def(
            "load",
            [](Worker& self, std::size_t jobId, const py::object& blockIds,
               const py::object& pointers, const py::object& sizes, const py::object& offsets,
               const std::string& description, std::uintptr_t prerequisiteHandle) {
                JobDescriptor job =
                    PackedJob(blockIds, pointers, sizes, offsets, description, prerequisiteHandle);
                const Status st = WithoutGil([&] { return self.Load(jobId, std::move(job)); });
                if (st.Failure()) { throw UcmError(st); }
            },
            py::arg("job_id"), py::arg("block_ids"), py::arg("pointers"), py::arg("sizes"),
            py::arg("offsets"), py::arg("description") = std::string(),
            py::arg("prerequisite_handle") = std::uintptr_t{0})
        .def(
            "dump",
            [](Worker& self, std::size_t jobId, const py::object& blockIds,
               const py::object& pointers, const py::object& sizes, const py::object& offsets,
               const std::string& description, std::uintptr_t prerequisiteHandle) {
                JobDescriptor job =
                    PackedJob(blockIds, pointers, sizes, offsets, description, prerequisiteHandle);
                const Status st = WithoutGil([&] { return self.Dump(jobId, std::move(job)); });
                if (st.Failure()) { throw UcmError(st); }
            },
            py::arg("job_id"), py::arg("block_ids"), py::arg("pointers"), py::arg("sizes"),
            py::arg("offsets"), py::arg("description") = std::string(),
            py::arg("prerequisite_handle") = std::uintptr_t{0})
        .def(
            "prefetch",
            [](Worker& self, std::size_t jobId, const py::object& blockIds) {
                std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                const Status st = WithoutGil([&] { return self.Prefetch(jobId, std::move(ids)); });
                if (st.Failure()) { throw UcmError(st); }
            },
            py::arg("job_id"), py::arg("block_ids"))
        .def(
            "offload",
            [](Worker& self, std::size_t jobId, const py::object& blockIds) {
                std::vector<BlockId> ids = ToBlockIdVector(blockIds);
                const Status st = WithoutGil([&] { return self.Offload(jobId, std::move(ids)); });
                if (st.Failure()) { throw UcmError(st); }
            },
            py::arg("job_id"), py::arg("block_ids"))
        .def("get_finished",
             [](Worker& self) { return WithoutGil([&] { return self.GetFinished(); }); })
        .def(
            "wait",
            [](Worker& self, std::size_t jobId) {
                const Status st = WithoutGil([&] { return self.Wait(jobId); });
                if (st.Failure()) { throw UcmError(st); }
            },
            py::arg("job_id"));

    py::class_<Assembler>(m, "Assembler")
        .def(py::init([](const py::dict& config, const py::dict& runtime) {
                 const Dict cfg = ToDict(config);
                 const Dict rt = ToDict(runtime);
                 py::gil_scoped_release release;
                 auto result = Assembler::Create(cfg, rt);
                 if (!result) { throw UcmError(result.Error()); }
                 return std::move(result.Value());
             }),
             py::arg("config"), py::arg("runtime") = py::dict())
        .def("get_scheduler", &Assembler::GetScheduler, py::return_value_policy::reference_internal)
        .def("get_worker", &Assembler::GetWorker, py::return_value_policy::reference_internal);
}
